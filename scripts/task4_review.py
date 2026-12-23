"""Task 4 part 1: payment comparison (petition vs reply), clickable evidence, claim checks, scoring.

    python scripts/task4_review.py
Writes artifacts/task4/review/*.json|md and evidence PNGs. Reference files are read ONLY at the end, to CHECK results.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.config import ARTIFACTS, DATA, MATTER_A, MATTER_B
from vaidh.corpus import load_documents
from vaidh.registry import Registry
from vaidh.payments import extract_document_payment, compare_documents, evidence_ref
from vaidh.claims import ClaimChecker, score_claims
from vaidh.pdfio import span_boxes, render_page_png

OUT = ARTIFACTS / "task4" / "review"; (OUT / "evidence").mkdir(parents=True, exist_ok=True)
reg = Registry(ARTIFACTS / "task4" / "store"); reg.reset(); reg = Registry(ARTIFACTS / "task4" / "store")
M = DATA / "matters"
for f in ("petition", "response_v1", "response_v2"):
    r = reg.ingest(M / "matter-a" / f"{f}.pdf", MATTER_A); print(f"{f}: {r.decision} -> {r.document_id}@{r.version_id}")
for f in ("private_note", "response"):
    reg.ingest(M / "matter-b" / f"{f}.pdf", MATTER_B)

def doc_payment(did, vid, role):
    v = reg.get_version(MATTER_A, did, vid, MATTER_A)
    return extract_document_payment([reg.page(v, p) for p in v.pages_processed], role, did, vid), v

report = {"comparisons": {}, "evidence": {}}
md = ["# Payment comparison - Client A\n"]
pet, pet_v = doc_payment("matter-a-petition", "v1", "petition")
for vid in ("v1", "v2"):
    rep, rep_v = doc_payment("matter-a-response", vid, "reply")
    rows = compare_documents(pet, rep)
    md += [f"## Petition vs reply {vid}" + ("  (current selection after the correction)" if vid == "v2" else "  (original reply)"), "",
           "| Field | Petition (petitioner's assertion) | Reply (respondent's assertion) | Comparison |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r.field} | {r.left.display} | {r.right.display} | {r.comparison}{' - FLAGGED' if r.flagged else ''} |")
    md += ["", f"_{pet.caveat}_", ""]
    report["comparisons"][vid] = [{"field": r.field, "petition": r.left.to_dict(), "reply": r.right.to_dict(),
                                   "comparison": r.comparison, "flagged": r.flagged, "why": r.explanation} for r in rows]
    # clickable evidence: open the exact sentence via a version-pinned link and render the highlighted page
    for r in rows:
        for side, fv, v, d in (("petition", r.left, pet_v, pet), ("reply", r.right, rep_v, rep)):
            if fv.evidence is None or r.field == "payment_status":
                continue
            uri = evidence_ref(reg, MATTER_A, d.document_id, d.version_id, fv.evidence)
            opened = reg.open_source(uri, MATTER_A)
            rects = span_boxes(opened["page_text"], fv.evidence.start, fv.evidence.end)
            png = OUT / "evidence" / f"{vid}_{r.field}_{side}.png"
            png.write_bytes(render_page_png(opened["pdf_path"], fv.evidence.page, rects))
            report["evidence"][f"{vid}/{r.field}/{side}"] = {"uri": uri, "label": opened["label"], "quote": opened["quote"],
                                                            "page": fv.evidence.page, "offsets": [fv.evidence.start, fv.evidence.end],
                                                            "stated_by": fv.stated_by, "png": str(png.relative_to(ARTIFACTS)),
                                                            "notice": opened["notice"]}
# old citation after selecting v2
reg.select_current(MATTER_A, "matter-a-response", "v2", MATTER_A)
old = reg.open_source(report["evidence"]["v1/amount_paid/reply"]["uri"], MATTER_A)
report["old_citation_after_selecting_v2"] = {"quote": old["quote"], "notice": old["notice"], "current": old["current_version"]}
print("old v1 citation still opens:", " ".join(old["quote"].split()), "|", old["notice"])

# ---------------------------------------------------------------- claims
pub = {d["document_id"]: d for d in load_documents()}
checker = ClaimChecker(reg, pub, MATTER_A)
rows = [json.loads(l) for l in open(DATA / "references/claim_checks.jsonl", encoding="utf-8")]
results = [checker.check(r["claim_id"], r["claim"], r["cited_evidence"]) for r in rows]
score = score_claims(results, rows)             # expected decisions are used HERE and nowhere else
by = {r.claim_id: r for r in results}
report["claims"] = {"results": [r.to_dict() for r in results], "score": score,
                    "counterfactual": {"statement": by["C03"].claim, "with_original_reply_v1": by["C03"].decision,
                                       "with_corrected_reply_v2": by["C04"].decision, "why_changed": by["C04"].reason}}
md += ["## Claim checks (C01-C09)", "", "| Claim | Decision | Expected | Correct | Reason |", "|---|---|---|---|---|"]
for r in score["rows"]:
    md.append(f"| {r['claim_id']} | {r['decision']} | {r['expected']} | {'yes' if r['correct'] else 'NO'} | {r['reason'][:140]} |")
md += ["", f"Accuracy {score['accuracy']:.1%} ({score['correct']}/9) | false acceptance {score['false_acceptance_rate']:.1%} ({score['false_accepts']}) | "
       f"supported accepted {score['supported_claims_accepted']} | counts {score['decision_counts']} | needs review: {score['needs_review_count']}", "",
       "**Counterfactual (C03 vs C04):** same statement, only the cited evidence changed: "
       f"v1 sentence -> {by['C03'].decision}; corrected v2 sentence -> {by['C04'].decision}.", "",
       "**Limitation:** the rules were written after reading these nine claims, so 9/9 is optimistic; the checker handles templated "
       "'<party> says/states that ...' wording and falls back to needs_review otherwise (see tests/test_task4.py for 14 extra claims)."]
# ---------------------------------------------------------------- reference CHECK (never used to fill the app)
ref = json.load(open(DATA / "references/review_example.json", encoding="utf-8"))
chk = []
for f in ref["fields"]:
    for side, d in (("petition", pet), ("response_v1", doc_payment("matter-a-response", "v1", "reply")[0])):
        got = d.fields[f["field"]]
        chk.append({"field": f["field"], "side": side, "reference": f[side]["value"], "extracted": got.value if got.state == "asserted" else None,
                    "match": (got.value if got.state == "asserted" else None) == f[side]["value"]})
report["reference_check"] = chk
print("reference check:", sum(c["match"] for c in chk), "/", len(chk), "fields match")
(OUT / "review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
(OUT / "review_report.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md[-12:]))
