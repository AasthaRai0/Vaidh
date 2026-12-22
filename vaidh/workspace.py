"""Task 5 - one scoped service layer in front of everything a client can see or produce.

Rules enforced HERE (the UI and scripts only call these methods):
  * Every method takes the selected client folder (`scope`). Public law is shared; a client's files, meeting
    transcripts, generated minutes and cached results live under that client and are refused to anyone else.
  * Cached answers are stored in a per-client folder AND keyed by (scope, exact file bytes, operation, parameters),
    so a client switch or a corrected file can never hit a stale entry. Entries re-check their own scope on read.
  * Every operation records its steps. A failure becomes a structured error (`code`, `failed_step`, message, hint)
    plus a diagnostics row (no private text, only ids/hashes/step names), never a stack trace and never an invented answer.

Which saved answers must be recomputed when ... (brainstorm Q2)
  file corrected  -> payment comparison, invoice answer, claim decisions: their keys contain the sha256 of each exact
                     file copy used, so a new copy = new key; old entries stay valid for the old copy (old citations).
  reply re-selected -> the comparison key contains whichever copy is current, so it follows the selection.
  client changes  -> nothing is shared: keys contain the scope and the files live in separate folders.
  model changes   -> minutes key contains the sha256 of the model weights.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import config
from .minutes import generate_minutes
from .ner import extract_entities
from .payments import compare_documents, extract_document_payment, evidence_ref
from .pdfio import ExtractionError
from .registry import AccessDenied, Registry, cache_key, sha256_file


class NotFound(Exception):
    pass


# ----------------------------------------------------------------------------------------------- diagnostics
class OpTrace:
    """Collects the steps of one operation (name, status, seconds)."""

    def __init__(self, op: str, scope: str, ctx: dict):
        self.op, self.scope, self.ctx, self.steps = op, scope, ctx, []
        self.id = uuid.uuid4().hex[:10]

    @contextmanager
    def step(self, name: str):
        t = time.perf_counter()
        rec = {"step": name, "status": "running", "seconds": 0.0}
        self.steps.append(rec)
        try:
            yield
            rec["status"] = "ok"
        except BaseException as e:
            rec.update(status="failed", error_type=type(e).__name__)
            raise
        finally:
            rec["seconds"] = round(time.perf_counter() - t, 4)


def _classify(e: Exception, trace: OpTrace) -> dict:
    failed = next((s["step"] for s in trace.steps if s["status"] == "failed"), "unknown")
    if isinstance(e, ExtractionError):
        table = {"open_pdf": ("FILE_UNREADABLE", "The file could not be opened as a PDF (damaged, encrypted or not a PDF).",
                              "Check the file, export it again, or upload a different copy.", False),
                 "ocr_language_data": ("OCR_UNAVAILABLE", "OCR language data is not installed, so this page could not be read.",
                                       "Install the Tesseract language pack (for Hindi: tesseract-ocr-hin) and retry.", False),
                 "page_range": ("PAGE_NOT_FOUND", "The requested page does not exist in this file.", "Choose a page inside the document.", False)}
        code, msg, hint, retry = table.get(e.step, ("EXTRACTION_FAILED", f"Reading the file failed at step '{e.step}'.", "Retry; if it persists, the file may be unreadable.", True))
        return {"code": code, "failed_step": failed, "extraction_step": e.step, "message": msg, "hint": hint, "retryable": retry}
    name = type(e).__name__
    if name == "ModelUnavailable":
        return {"code": "MODEL_UNAVAILABLE", "failed_step": failed, "message": "The meeting-role model is not available, so no roles or minutes were generated.",
                "hint": "Train it (python scripts/train_meeting.py) or restore the model folder, then retry.", "retryable": False}
    if isinstance(e, AccessDenied):
        return {"code": "ACCESS_DENIED", "failed_step": failed, "message": str(e), "hint": "Select the client folder that owns this item.", "retryable": False}
    if isinstance(e, NotFound):
        return {"code": "NOT_FOUND", "failed_step": failed, "message": str(e), "hint": "Import the document first or check the selection.", "retryable": False}
    return {"code": "INTERNAL_ERROR", "failed_step": failed, "message": f"Unexpected {name} while running '{trace.op}'.",
            "hint": "Retry once; the diagnostics log identifies the failing step.", "retryable": True}


class Diagnostics:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, trace: OpTrace, ok: bool, error: dict | None, exc: Exception | None):
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "op_id": trace.id, "operation": trace.op, "scope": trace.scope, "ok": ok,
               "context": trace.ctx, "steps": trace.steps}
        if error:
            row["error"] = {k: error[k] for k in ("code", "failed_step", "message")}
            row["exception"] = f"{type(exc).__name__}"           # type only: messages may contain private paths/text
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def tail(self, n: int = 10, scope: str | None = None) -> list[dict]:
        """Last n rows. Pass `scope` to see only that client's rows (the UI always does: file names and operations of
        another client are themselves private)."""
        if not self.path.exists():
            return []
        rows = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines()]
        if scope is not None:
            rows = [r for r in rows if r["scope"] in (scope, config.SCOPE_PUBLIC)]
        return rows[-n:]


# ----------------------------------------------------------------------------------------------- scoped cache
class ScopedCache:
    def __init__(self, root: Path):
        self.root = root
        self.hits = self.misses = 0

    def _path(self, scope: str, key: str) -> Path:
        if scope not in config.VALID_SCOPES:
            raise ValueError(f"unknown scope {scope!r}")
        return self.root / scope / f"{key}.json"

    def get(self, scope: str, key: str):
        p = self._path(scope, key)
        if not p.exists():
            self.misses += 1
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("scope") != scope or d.get("key") != key:       # defence in depth: never serve a mislabeled entry
            self.misses += 1
            return None
        self.hits += 1
        return d["value"]

    def put(self, scope: str, key: str, value, meta: dict):
        p = self._path(scope, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"scope": scope, "key": key, "meta": meta, "created": time.time(), "value": value},
                                ensure_ascii=False, default=str), encoding="utf-8")

    def keys(self, scope: str) -> list[str]:
        d = self.root / scope
        return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


# ----------------------------------------------------------------------------------------------- workspace
def _role_of(document_id: str) -> str:
    return "petition" if document_id.endswith("petition") else "reply" if document_id.endswith(("response", "reply")) else "document"


class Workspace:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.STORE / "workspace")
        self.reg = Registry(self.root / "registry")
        self.cache = ScopedCache(self.root / "cache")
        self.diag = Diagnostics(self.root / "logs" / "diagnostics.jsonl")
        self.meet_dir = self.root / "meetings"
        self._weights_sha: dict[str, str] = {}

    # ---------------------------------------------------------------- operation wrapper
    def run(self, op: str, scope: str, fn, **ctx) -> dict:
        """Run fn(trace) -> value. Always returns {'ok', 'value'|'error', 'steps', 'op_id'}; never raises."""
        trace = OpTrace(op, scope, ctx)
        try:
            value = fn(trace)
            self.diag.write(trace, True, None, None)
            return {"ok": True, "value": value, "steps": trace.steps, "op_id": trace.id}
        except Exception as e:                                         # noqa: BLE001 - converted to a structured error
            err = _classify(e, trace)
            self.diag.write(trace, False, err, e)
            return {"ok": False, "error": err, "steps": trace.steps, "op_id": trace.id}

    # ---------------------------------------------------------------- documents
    def import_file(self, path, scope: str, **kw) -> dict:
        path = Path(path)
        def go(t: OpTrace):
            with t.step("hash_file"):
                sha = sha256_file(path)
            with t.step("extract_and_register"):
                r = self.reg.ingest(path, scope, **kw)
            return {"decision": r.decision, "document_id": r.document_id, "version_id": r.version_id, "reason": r.reason,
                    "similarity": r.similarity, "diff": r.diff, "matched_filename": r.matched_filename, "sha256": sha}
        return self.run("import_file", scope, go, file=path.name)

    def documents(self, scope: str) -> list[dict]:
        return self.reg.list_documents(scope)

    def import_public_samples(self) -> list[dict]:
        """The four pages the assignment asks to process (native text or OCR), registered as PUBLIC documents."""
        req = json.loads((config.DATA / "required_inputs.json").read_text(encoding="utf-8"))
        out = []
        for smp in req["pdf_processing_samples"]:
            mode = "ocr" if smp.get("mode") == "ocr" else "auto"
            out.append(self.import_file(config.PACK / smp["path"], config.SCOPE_PUBLIC, pages=smp["pages"], lang=smp["language"],
                                        synthetic=smp.get("synthetic", False), mode=mode))
        return out

    def petition_research_inputs(self, scope: str, petition_id: str) -> dict:
        """Question + counter-evidence query derived from the CURRENT copy of the client's petition (its own words)."""
        def go(t: OpTrace):
            with t.step("resolve_current_copy"):
                v = self._current(scope, petition_id)
            with t.step("derive_question"):
                from .answer import derive_petition_question
                d = derive_petition_question("\n".join(self.reg.page(v, p).text for p in v.pages_processed))
            return {**d, "petition": {"document_id": v.document_id, "version": v.version_id}}
        return self.run("petition_question", scope, go, petition=petition_id)

    def select_reply(self, scope: str, document_id: str, version_id: str) -> None:
        self.reg.select_current(scope, document_id, version_id, scope)

    def open_source(self, uri: str, scope: str) -> dict:
        return self.reg.open_source(uri, scope)

    def _current(self, scope: str, document_id: str):
        vid = self.reg.current_version(scope, document_id)
        if vid is None:
            raise NotFound(f"no document '{document_id}' in this client folder")
        return self.reg.get_version(scope, document_id, vid, scope)

    # ---------------------------------------------------------------- payment comparison (follows the current selection)
    def payment_comparison(self, scope: str, petition_id: str, reply_id: str) -> dict:
        def go(t: OpTrace):
            with t.step("resolve_current_copies"):
                pv, rv = self._current(scope, petition_id), self._current(scope, reply_id)
            key = cache_key(scope, f"{pv.file_sha256}+{rv.file_sha256}", "payment_comparison", "v1")
            with t.step("cache_lookup"):
                hit = self.cache.get(scope, key)
            if hit is not None:
                return {**hit, "cache": "hit"}
            with t.step("extract_fields"):
                pet = extract_document_payment([self.reg.page(pv, p) for p in pv.pages_processed], "petition", pv.document_id, pv.version_id)
                rep = extract_document_payment([self.reg.page(rv, p) for p in rv.pages_processed], "reply", rv.document_id, rv.version_id)
            with t.step("compare"):
                rows = compare_documents(pet, rep)
            with t.step("link_evidence"):
                out = {"scope": scope, "petition": {"document_id": pv.document_id, "version": pv.version_id, "file": pv.filename},
                       "reply": {"document_id": rv.document_id, "version": rv.version_id, "file": rv.filename,
                                 "other_versions": [v.version_id for v in self.reg.versions(scope, rv.document_id) if v.version_id != rv.version_id]},
                       "rows": [], "caveat": pet.caveat}
                for r in rows:
                    row = {"field": r.field, "comparison": r.comparison, "flagged": r.flagged, "why": r.explanation}
                    for side, fv, v in (("petition", r.left, pv), ("reply", r.right, rv)):
                        d = fv.to_dict()
                        d["uri"] = evidence_ref(self.reg, scope, v.document_id, v.version_id, fv.evidence) if fv.evidence else None
                        row[side] = d
                    out["rows"].append(row)
            with t.step("cache_store"):
                self.cache.put(scope, key, out, {"inputs": [pv.file_sha256, rv.file_sha256], "operation": "payment_comparison"})
            return {**out, "cache": "miss"}
        return self.run("payment_comparison", scope, go, petition=petition_id, reply=reply_id)

    # ---------------------------------------------------------------- 'what does this client's file say about invoice X?'
    def ask_invoice(self, scope: str, invoice_id: str) -> dict:
        def go(t: OpTrace):
            with t.step("collect_documents"):
                docs = [d for d in self.reg.list_documents(scope) if d["scope"] == scope and d["is_current"]]
            used, totals, payments = [], [], []
            with t.step("read_sentences"):
                for d in docs:
                    v = self.reg.get_version(scope, d["document_id"], d["version_id"], scope)
                    pages = [self.reg.page(v, p) for p in v.pages_processed]
                    if not any(invoice_id in p.text for p in pages):
                        continue
                    used.append({"document_id": v.document_id, "version": v.version_id, "file": v.filename})
                    from .answer import split_sentences
                    for p in pages:
                        for a, b in split_sentences(p.text):
                            s = p.text[a:b]
                            if invoice_id in s:
                                amts = [e for e in extract_entities(s) if e.label == "AMOUNT" and e.value is not None]
                                if amts:
                                    from .payments import Evidence
                                    totals.append({"document": v.document_id, "invoice_amount": amts[0].value, "sentence": " ".join(s.split()),
                                                   "uri": evidence_ref(self.reg, scope, v.document_id, v.version_id, Evidence(p.page, a, b, s))})
                    role = _role_of(v.document_id)
                    dp = extract_document_payment(pages, role, v.document_id, v.version_id)
                    for f in ("amount_paid", "payment_date"):
                        fv = dp.fields[f].to_dict()
                        fv["document"] = v.document_id
                        fv["stated_by"] = dp.fields[f].stated_by if role != "document" else f"statement in {v.filename}"
                        fv["uri"] = evidence_ref(self.reg, scope, v.document_id, v.version_id, dp.fields[f].evidence) if dp.fields[f].evidence else None
                        payments.append(fv)
            return {"scope": scope, "invoice_id": invoice_id, "documents_used": used, "invoice_amounts": totals, "payment_statements": payments,
                    "caveat": "Values are statements made in the listed documents; they are not court findings and do not prove payment."}
        return self.run("ask_invoice", scope, go, invoice=invoice_id)

    # ---------------------------------------------------------------- meetings (private to the client that owns them)
    def register_meeting(self, scope: str, meeting_row: dict, transcript_path: Path) -> str:
        mid = meeting_row["meeting_id"]
        d = self.meet_dir / scope; d.mkdir(parents=True, exist_ok=True)
        text = Path(transcript_path).read_text(encoding="utf-8")
        (d / f"{mid}.txt").write_text(text, encoding="utf-8")
        (d / f"{mid}.json").write_text(json.dumps({"scope": scope, **meeting_row}, ensure_ascii=False), encoding="utf-8")
        return mid

    def meetings(self, scope: str) -> list[str]:
        d = self.meet_dir / scope
        return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

    def get_transcript(self, scope: str, meeting_id: str, requester: str) -> str:
        if requester != scope:                                   # a meeting is never public evidence, whatever its dataset split
            raise AccessDenied("This item is not available in the selected client folder.")
        p = self.meet_dir / scope / f"{meeting_id}.txt"
        if not p.exists():
            raise NotFound("meeting not found in this client folder")
        return p.read_text(encoding="utf-8")

    def _model_sha(self, model_dir: Path) -> str:
        key = str(model_dir)
        if key not in self._weights_sha:
            f = next((model_dir / n for n in ("model.safetensors", "pytorch_model.bin") if (model_dir / n).exists()), None)
            self._weights_sha[key] = sha256_file(f) if f else "no-weights"
        return self._weights_sha[key]

    def minutes(self, scope: str, meeting_id: str, requester: str | None = None, roles: str = "model",
                model_dir: Path | None = None) -> dict:
        """roles='model' (default) or 'gold_demo' (clearly labelled demo; uses the supplied labels)."""
        requester = requester or scope
        def go(t: OpTrace):
            with t.step("authorize_and_load_transcript"):
                text = self.get_transcript(scope, meeting_id, requester)
                row = json.loads((self.meet_dir / scope / f"{meeting_id}.json").read_text(encoding="utf-8"))
            mdir = Path(model_dir or config.ARTIFACTS / "meeting" / "model")
            sha = hashlib.sha256(text.encode()).hexdigest()
            key = cache_key(scope, sha, "minutes", f"{roles}|{self._model_sha(mdir) if roles == 'model' else 'gold'}|minutes-v1")
            with t.step("cache_lookup"):
                hit = self.cache.get(scope, key)
            if hit is not None:
                return {**hit, "cache": "hit"}
            if roles == "gold_demo":
                with t.step("use_gold_roles_demo"):
                    spans, source = [{**s, "role": s["label"]} for s in row["spans"]], "gold_labels_demo"
            else:
                with t.step("load_meeting_model"):
                    from .meeting_model import MeetingRoleModel
                    model = MeetingRoleModel(mdir)
                with t.step("predict_roles"):
                    preds = model.predict_meeting_row(row)
                    spans = [{**s, "role": p["role"], "confidence": p["confidence"]} for s, p in zip(row["spans"], preds)]
                    source = f"model:{mdir.name}:{self._model_sha(mdir)[:12]}"
            with t.step("build_minutes"):
                m = generate_minutes(meeting_id, scope, text, spans, source)
                m["span_roles"] = [{"span_id": s["span_id"], "turn_id": s["turn_id"], "speaker": s["speaker"], "role": s["role"],
                                    "confidence": s.get("confidence"), "text": s["text"]} for s in spans]   # the per-span roles the minutes were built from
            with t.step("cache_store"):
                self.cache.put(scope, key, m, {"inputs": [sha], "operation": "minutes", "roles": roles})
            return {**m, "cache": "miss"}
        res = self.run("minutes", scope, go, meeting=meeting_id, roles=roles)
        if not res["ok"] and res["error"]["code"] == "MODEL_UNAVAILABLE":
            # limited result: the transcript's own structure only. No roles, no decisions, no actions are guessed.
            try:
                text = self.get_transcript(scope, meeting_id, requester)
                turns = re.findall(r"^\[(M\d+)\]\s+([^:]+):", text, re.M)
                res["limited_result"] = {"transcript_available": True, "turns": len(turns), "speakers": sorted({s for _, s in turns}),
                                         "note": "Roles and minutes are unavailable without the model; nothing was inferred."}
            except Exception:                                          # noqa: BLE001
                pass
        return res
