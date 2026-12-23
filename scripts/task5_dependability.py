"""Task 5 - the dependability scenarios, end to end, through the scoped Workspace.

    python scripts/task5_dependability.py
Writes artifacts/task5/dependability_report.{json,md}; exits non-zero if any check fails.
"""
import json, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh import config
from vaidh.config import ARTIFACTS, DATA, MATTER_A, MATTER_B, SCOPE_PUBLIC
from vaidh.meeting_data import load_split
from vaidh.registry import AccessDenied
from vaidh.workspace import Workspace

OUT = ARTIFACTS / "task5"; OUT.mkdir(parents=True, exist_ok=True)
root = ARTIFACTS / "task5" / "workspace"; shutil.rmtree(root, ignore_errors=True)
ws = Workspace(root); M = DATA / "matters"
checks, log = [], {}
def check(name, ok, detail=""):
    checks.append({"check": name, "passed": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL "), name, "-", detail)

# ---------------------------------------------------------------- set-up
for f in ("petition", "response_v1"): ws.import_file(M / "matter-a" / f"{f}.pdf", MATTER_A)
for f in ("private_note", "response"): ws.import_file(M / "matter-b" / f"{f}.pdf", MATTER_B)
row = next(r for r in load_split("public_eval") if r["source_file"].endswith("client_a_meeting.txt"))
mid = ws.register_meeting(MATTER_A, row, config.PACK / row["source_file"])      # the meeting is client A's private evidence

# ---------------------------------------------------------------- 1. duplicate file
raw = DATA / "raw_pdfs"
ws.import_file(raw / "statute_contract_source_hi.pdf", SCOPE_PUBLIC, pages=[2], lang="hi", mode="native")
d = ws.import_file(raw / "statute_contract_source_hi_duplicate.pdf", SCOPE_PUBLIC, pages=[2], lang="hi", mode="native")
check("duplicate upload is recognised", d["ok"] and d["value"]["decision"] == "IDENTICAL_UPLOAD", d["value"]["reason"][:90])
log["duplicate"] = d["value"]

# ---------------------------------------------------------------- 2. corrected reply: current selection + old citation
c1 = ws.payment_comparison(MATTER_A, "matter-a-petition", "matter-a-response")["value"]
date1 = next(r for r in c1["rows"] if r["field"] == "payment_date")
old_uri = next(r for r in c1["rows"] if r["field"] == "payment_date")["reply"]["uri"]
check("before correction: reply date 28 March 2026", date1["reply"]["display"] == "28 March 2026", date1["reply"]["display"])
imp = ws.import_file(M / "matter-a/response_v2.pdf", MATTER_A)
check("corrected copy stored as a new version, v1 kept", imp["value"]["decision"] == "CORRECTED_COPY" and imp["value"]["version_id"] == "v2", imp["value"]["reason"][:90])
ws.select_reply(MATTER_A, "matter-a-response", "v2")
c2 = ws.payment_comparison(MATTER_A, "matter-a-petition", "matter-a-response")["value"]
date2 = next(r for r in c2["rows"] if r["field"] == "payment_date")
check("after selecting v2: reply date 30 March 2026 (fresh result, not the cached v1 one)", date2["reply"]["display"] == "30 March 2026" and c2["cache"] == "miss", f"cache={c2['cache']}")
check("petition date stays missing", date2["petition"]["state"] == "missing" and date2["comparison"] == "one_missing_one_asserted", date2["comparison"])
old = ws.open_source(old_uri, MATTER_A)
check("old v1 citation still opens the original 28 March wording and flags the newer copy",
      "28 March 2026" in old["quote"] and old["newer_versions"] == ["v2"], old["notice"])
log["revision"] = {"v1_date": date1["reply"]["display"], "v2_date": date2["reply"]["display"], "old_citation_quote": " ".join(old["quote"].split()), "notice": old["notice"]}

# ---------------------------------------------------------------- 3. client A and client B asked the same invoice question
qa = ws.ask_invoice(MATTER_A, "INV-2026-017")["value"]; qb = ws.ask_invoice(MATTER_B, "INV-2026-017")["value"]
ja, jb = json.dumps(qa), json.dumps(qb)
a_pay = {p["document"] + ":" + p["field"]: p["display"] for p in qa["payment_statements"]}
check("client A answer uses only A's documents", {d["document_id"] for d in qa["documents_used"]} == {"matter-a-petition", "matter-a-response"}, str(a_pay))
check("client A: reply amount/date from the SELECTED v2", a_pay.get("matter-a-response:payment_date") == "30 March 2026", a_pay.get("matter-a-response:payment_date", ""))
secrets_a = ["A-CEDAR-741", "Aster Components", "ASTER COMPONENTS", "Horizon Assemblies", "INR 80,000", "TXN-CEDAR-17"]
leaks = [s for s in secrets_a if s in jb]
check("client B answer contains none of client A's private text", not leaks, f"leaked: {leaks}" if leaks else "no A text/reference in B's answer")
check("client B answer comes from B's documents", {d["document_id"] for d in qb["documents_used"]} == {"matter-b-private-note", "matter-b-response"}, str({p['document'] + ':' + p['field']: p['display'] for p in qb['payment_statements']}))
log["invoice_a"], log["invoice_b"] = qa, qb

# ---------------------------------------------------------------- 4. after the switch to B, A's transcript, minutes and cache stay closed
ma = ws.minutes(MATTER_A, mid, roles="gold_demo")                         # creates a cached A result (labelled demo roles)
check("A's own minutes work (demo roles) and are cached", ma["ok"] and ma["value"]["cache"] == "miss", ma["value"]["role_source"])
ma2 = ws.minutes(MATTER_A, mid, roles="gold_demo")
check("repeat request is served from A's cache", ma2["ok"] and ma2["value"]["cache"] == "hit")
res_t = ws.run("read_transcript", MATTER_B, lambda t: ws.get_transcript(MATTER_A, mid, MATTER_B))
res_m = ws.minutes(MATTER_A, mid, requester=MATTER_B, roles="gold_demo")
check("B cannot read A's meeting transcript", (not res_t["ok"]) and res_t["error"]["code"] == "ACCESS_DENIED", res_t["error"]["message"])
check("B cannot obtain A's minutes (even though they are cached)", (not res_m["ok"]) and res_m["error"]["code"] == "ACCESS_DENIED")
try:
    ws.open_source(old_uri, MATTER_B); opened = True
except AccessDenied as e:
    opened = False; msg = str(e)
check("B cannot open A's evidence link; the refusal does not confirm what exists", not opened and "A-CEDAR" not in msg and "matter-a" not in msg, msg)
keys_a, keys_b = ws.cache.keys(MATTER_A), ws.cache.keys(MATTER_B)
check("B's cache folder holds none of A's entries and A's keys miss under B", not (set(keys_a) & set(keys_b)) and all(ws.cache.get(MATTER_B, k) is None for k in keys_a), f"A has {len(keys_a)} entries, B has {len(keys_b)}")
check("B's document list never shows A's files", all(d["scope"] in (MATTER_B, SCOPE_PUBLIC) for d in ws.documents(MATTER_B)))
check("same file bytes uploaded by B never merges with A's copy", ws.import_file(M / "matter-a/response_v1.pdf", MATTER_B)["value"]["decision"] == "NEW_DOCUMENT")

# ---------------------------------------------------------------- 5. failures: clear message + diagnostics, system keeps working
bad = Path(tempfile.mkdtemp()) / "scan_0042.pdf"; bad.write_bytes(b"%PDF-1.4 this file is damaged")
f1 = ws.import_file(bad, MATTER_A)
check("unreadable file: structured FILE_UNREADABLE error naming the failing step",
      (not f1["ok"]) and f1["error"]["code"] == "FILE_UNREADABLE" and f1["error"]["extraction_step"] == "open_pdf", f"{f1['error']['message']} | steps: {[(s['step'], s['status']) for s in f1['steps']]}")
f2 = ws.minutes(MATTER_A, mid, roles="model", model_dir=Path(tempfile.mkdtemp()) / "no_such_model")
check("model unavailable: MODEL_UNAVAILABLE + a limited, honest result (no invented roles)",
      (not f2["ok"]) and f2["error"]["code"] == "MODEL_UNAVAILABLE" and f2["limited_result"]["transcript_available"] and "decisions" not in f2["limited_result"],
      f"failed step: {f2['error']['failed_step']}; limited: {f2['limited_result']}")
after = ws.import_file(M / "matter-a/response_v1.pdf", MATTER_A)
check("system keeps working after both failures", after["ok"])
diag = ws.diag.tail(6)
check("diagnostics log identifies the failed step and holds no document text", any(r.get("error", {}).get("failed_step") for r in diag) and "A-CEDAR" not in json.dumps(diag) and "Aster" not in json.dumps(diag))
log["failures"] = {"unreadable": {k: f1[k] for k in ("error", "steps", "op_id")}, "model": {k: f2[k] for k in ("error", "steps", "op_id", "limited_result")}, "diagnostics_tail": diag}

# ---------------------------------------------------------------- report
(OUT / "dependability_report.json").write_text(json.dumps({"checks": checks, "details": log}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
L = ["# Task 5 - dependability scenarios", "", "| Check | Result | Detail |", "|---|---|---|"] + [f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {str(c['detail'])[:150]} |" for c in checks]
(OUT / "dependability_report.md").write_text("\n".join(L), encoding="utf-8")
failed = [c for c in checks if not c["passed"]]
print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed"); sys.exit(1 if failed else 0)
