"""Task 1/5 - document identity, versions, duplicate detection and source links.

Decision for every upload (within ONE scope - public / matter-a / matter-b):
  IDENTICAL_UPLOAD  same file bytes (sha256)              -> add filename alias, no new version
  SAME_CONTENT      different bytes, same normalised text -> add alias, no new version
  CORRECTED_COPY    very similar text + same anchor ids   -> new version of that logical document
  NEW_DOCUMENT      anything else                         -> new logical document

Scopes are never compared with each other, so uploading client B's file can never reveal (or
merge with) client A's private document - even when both mention the same invoice number.

Source links are *version pinned*:  vaidh://<scope>/<document_id>@<version_id>#p<page>:<start>-<end>
Opening an old link always returns the original version's text and says whether a newer copy exists.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

from . import config
from .ner import extract_entities
from .pdfio import PageText, extract_all_pages, extract_page, ExtractionError


class AccessDenied(Exception):
    """Deliberately generic: never say whether the other client's file exists."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash(pages: list[PageText]) -> str:
    joined = "\n".join(re.sub(r"\s+", " ", p.text).strip() for p in pages)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _slug(stem: str) -> str:
    stem = re.sub(r"[_-]?v\d+$", "", stem, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")


def _version_hint(stem: str) -> str | None:
    m = re.search(r"v(\d+)$", stem, re.I)
    return f"v{int(m.group(1))}" if m else None


def _anchors(text: str) -> set[str]:
    """Identifiers that tie a copy to its case (PO / invoice / matter refs)."""
    return {e.text for e in extract_entities(text) if e.label == "REFERENCE_ID"}


@dataclass(frozen=True)
class SourceRef:
    scope: str
    document_id: str
    version_id: str
    page: int
    start: int
    end: int

    def uri(self) -> str:
        return f"vaidh://{self.scope}/{self.document_id}@{self.version_id}#p{self.page}:{self.start}-{self.end}"

    @staticmethod
    def parse(uri: str) -> "SourceRef":
        m = re.fullmatch(r"vaidh://([\w-]+)/([\w.-]+)@([\w.-]+)#p(\d+):(\d+)-(\d+)", uri)
        if not m:
            raise ValueError(f"malformed source link: {uri!r}")
        return SourceRef(m[1], m[2], m[3], int(m[4]), int(m[5]), int(m[6]))


@dataclass
class VersionRecord:
    document_id: str
    version_id: str
    scope: str
    filename: str
    aliases: list[str]
    file_sha256: str
    content_sha256: str
    blob: str  # path of the immutable stored copy, relative to STORE
    n_pages: int
    pages: list[dict]  # PageText.to_json() for processed pages
    pages_processed: list[int]
    lang: str
    synthetic: bool
    ingested_at: float
    note: str = ""


@dataclass
class IngestResult:
    decision: str
    document_id: str
    version_id: str
    scope: str
    reason: str
    similarity: float | None = None
    diff: list[str] = field(default_factory=list)
    matched_filename: str | None = None


class Registry:
    def __init__(self, store: Path | None = None):
        self.store = Path(store or config.STORE)
        self.store.mkdir(parents=True, exist_ok=True)
        (self.store / "blobs").mkdir(exist_ok=True)
        self.db_path = self.store / "registry.json"
        self.db: dict = {"versions": [], "current": {}}  # current: "scope/document_id" -> version_id
        if self.db_path.exists():
            self.db = json.loads(self.db_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ persistence
    def _save(self):
        tmp = self.db_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.db, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.db_path)

    def reset(self):
        shutil.rmtree(self.store, ignore_errors=True)
        self.__init__(self.store)

    # ------------------------------------------------------------------ queries (always scope-checked)
    @staticmethod
    def _check_scope(scope: str, requester: str):
        if scope != config.SCOPE_PUBLIC and scope != requester:
            raise AccessDenied("This item is not available in the selected client folder.")

    def versions(self, scope: str, document_id: str | None = None) -> list[VersionRecord]:
        out = [VersionRecord(**v) for v in self.db["versions"] if v["scope"] == scope
               and (document_id is None or v["document_id"] == document_id)]
        return sorted(out, key=lambda v: (v.document_id, int(v.version_id[1:])))

    def list_documents(self, requester: str) -> list[dict]:
        """Everything `requester` may see: public + own scope. Never anyone else's."""
        rows = []
        for v in self.db["versions"]:
            if v["scope"] in (config.SCOPE_PUBLIC, requester):
                rows.append({k: v[k] for k in ("scope", "document_id", "version_id", "filename", "aliases",
                                               "file_sha256", "n_pages", "pages_processed")}
                            | {"is_current": self.current_version(v["scope"], v["document_id"]) == v["version_id"]})
        return rows

    def get_version(self, scope: str, document_id: str, version_id: str, requester: str) -> VersionRecord:
        self._check_scope(scope, requester)
        for v in self.db["versions"]:
            if (v["scope"], v["document_id"], v["version_id"]) == (scope, document_id, version_id):
                return VersionRecord(**v)
        raise KeyError(f"unknown document version {scope}/{document_id}@{version_id}")

    def current_version(self, scope: str, document_id: str) -> str | None:
        return self.db["current"].get(f"{scope}/{document_id}")

    def select_current(self, scope: str, document_id: str, version_id: str, requester: str) -> None:
        """The user explicitly chooses which copy is 'the reply to use now'. Nothing is deleted."""
        self.get_version(scope, document_id, version_id, requester)
        self.db["current"][f"{scope}/{document_id}"] = version_id
        self._save()

    def page(self, v: VersionRecord, page: int) -> PageText:
        for p in v.pages:
            if p["page"] == page:
                return PageText.from_json(p)
        raise KeyError(f"page {page} of {v.document_id}@{v.version_id} was not processed")

    def blob_path(self, v: VersionRecord) -> Path:
        return self.store / v.blob

    # ------------------------------------------------------------------ ingest
    def ingest(self, path, scope: str, pages: list[int] | None = None, lang: str = "en",
               synthetic: bool = False, mode: str = "auto", note: str = "",
               document_id: str | None = None) -> IngestResult:
        """Process a PDF (all pages, or only `pages`) and register it. Raises ExtractionError on failure."""
        if scope not in config.VALID_SCOPES:
            raise ValueError(f"unknown scope {scope!r}")
        path = Path(path)
        file_hash = sha256_file(path)  # fails loudly (FileNotFoundError) on a bad path

        # 1. identical bytes in the SAME scope?
        for v in self.db["versions"]:
            if v["scope"] == scope and v["file_sha256"] == file_hash:
                if path.name not in v["aliases"]:
                    v["aliases"].append(path.name)
                    self._save()
                return IngestResult("IDENTICAL_UPLOAD", v["document_id"], v["version_id"], scope,
                                    f"File bytes are identical (sha256 {file_hash[:12]}…) to "
                                    f"'{v['filename']}'. Recorded '{path.name}' as an alias; no new version.",
                                    1.0, matched_filename=v["filename"])

        # 2. extract text (this is the expensive step, so duplicates above skip it)
        if pages is None:
            ptexts = extract_all_pages(str(path), lang, mode)
        else:
            ptexts = [extract_page(str(path), p, lang, mode) for p in pages]
        import pymupdf
        with pymupdf.open(str(path)) as d:
            n_pages = len(d)
        chash = content_hash(ptexts)
        text = "\n".join(p.text for p in ptexts)

        # 3. same text, different bytes?
        for v in self.db["versions"]:
            if v["scope"] == scope and v["content_sha256"] == chash and v["pages_processed"] == [p.page for p in ptexts]:
                v["aliases"].append(path.name)
                self._save()
                return IngestResult("SAME_CONTENT", v["document_id"], v["version_id"], scope,
                                    "Different file bytes but identical extracted text; treated as the same "
                                    "content (e.g. re-saved PDF).", 1.0, matched_filename=v["filename"])

        # 4. corrected copy of an existing logical document in this scope?
        best, best_sim = None, 0.0
        latest: dict[str, dict] = {}
        for v in self.db["versions"]:
            if v["scope"] == scope and (v["document_id"] not in latest or
                                        int(v["version_id"][1:]) > int(latest[v["document_id"]]["version_id"][1:])):
                latest[v["document_id"]] = v
        norm = lambda t: re.sub(r"\s+", " ", t).strip()
        for did, v in latest.items():
            old_text = "\n".join(p["text"] for p in v["pages"])
            sim = difflib.SequenceMatcher(None, norm(old_text), norm(text), autojunk=False).ratio()
            a, b = _anchors(old_text), _anchors(text)
            shared = len(a & b) / max(1, len(a | b))
            if sim > best_sim and sim >= 0.85 and shared >= 0.5:
                best, best_sim = v, sim
        stem = path.stem
        if best is not None:
            old_text = "\n".join(p["text"] for p in best["pages"])
            diff = [l for l in difflib.unified_diff(old_text.splitlines(), text.splitlines(), lineterm="", n=0)
                    if l[:1] in "+-" and not l.startswith(("+++", "---"))]
            did = best["document_id"]
            n = max(int(v["version_id"][1:]) for v in self.db["versions"]
                    if v["scope"] == scope and v["document_id"] == did) + 1
            vid = _version_hint(stem) if _version_hint(stem) and not any(
                v["scope"] == scope and v["document_id"] == did and v["version_id"] == _version_hint(stem)
                for v in self.db["versions"]) else f"v{n}"
            decision = "CORRECTED_COPY"
            reason = (f"{best_sim:.0%} text similarity and shared case identifiers with "
                      f"'{best['filename']}' ({best['version_id']}), but the text differs -> stored as {vid} "
                      f"of the same document. {best['version_id']} stays available.")
        else:
            did = document_id or f"{scope}-{_slug(stem)}"
            # avoid id clash with an unrelated doc that merely has the same filename stem
            if any(v["scope"] == scope and v["document_id"] == did for v in self.db["versions"]):
                did = f"{did}-{file_hash[:6]}"
            vid = _version_hint(stem) or "v1"
            decision, diff = "NEW_DOCUMENT", []
            reason = (f"No existing document in '{scope}' has >=85% similar text with shared case identifiers "
                      f"(closest similarity {best_sim:.0%}); registered as a new document.")
            best_sim = best_sim if latest else None

        # 5. store immutable blob + record
        blob_rel = f"blobs/{file_hash}.pdf"
        shutil.copyfile(path, self.store / blob_rel) if not (self.store / blob_rel).exists() else None
        rec = VersionRecord(did, vid, scope, path.name, [path.name], file_hash, chash, blob_rel, n_pages,
                            [p.to_json() for p in ptexts], [p.page for p in ptexts], lang, synthetic,
                            time.time(), note)
        self.db["versions"].append(asdict(rec))
        self.db["current"].setdefault(f"{scope}/{did}", vid)  # first copy is current until the user selects another
        self._save()
        return IngestResult(decision, did, vid, scope, reason, best_sim, diff,
                            best["filename"] if best else None)

    # ------------------------------------------------------------------ source links
    def make_ref(self, v: VersionRecord, page: int, start: int, end: int) -> SourceRef:
        return SourceRef(v.scope, v.document_id, v.version_id, page, start, end)

    def open_source(self, uri: str, requester: str) -> dict:
        """Resolve a version-pinned link. Old links keep returning their own version."""
        ref = SourceRef.parse(uri)
        v = self.get_version(ref.scope, ref.document_id, ref.version_id, requester)
        pt = self.page(v, ref.page)
        later = [x.version_id for x in self.versions(ref.scope, ref.document_id)
                 if int(x.version_id[1:]) > int(ref.version_id[1:])]
        cur = self.current_version(ref.scope, ref.document_id)
        notice = None
        if later:
            notice = (f"A newer copy exists ({', '.join(later)}); this link still shows the original "
                      f"{ref.version_id} wording. Current selection: {cur}.")
        return {"uri": uri, "ref": ref, "version": v, "page_text": pt,
                "quote": pt.text[ref.start:ref.end], "newer_versions": later, "current_version": cur,
                "is_current": cur == ref.version_id, "notice": notice,
                "pdf_path": str(self.blob_path(v)), "label": f"{v.filename} ({v.version_id}), page {ref.page}"}


# ---------------------------------------------------------------------- cache keys (Task 5)
def cache_key(scope: str, file_sha256: str, operation: str, params: str = "") -> str:
    """Every cached model output is keyed by client scope AND exact file bytes, so a correction
    (new bytes) or a client switch (new scope) can never hit another entry."""
    return hashlib.sha256(f"{scope}|{file_sha256}|{operation}|{params}".encode()).hexdigest()
