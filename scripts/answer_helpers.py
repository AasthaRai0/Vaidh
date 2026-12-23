"""Print the FACTS for the ten handwritten answers (assignment page 12) from YOUR artifacts.

    python scripts/answer_helpers.py all                 # writes artifacts/answer_facts.md (all ten)
    python scripts/answer_helpers.py 3 --query Q05       # one question (1..10, or q3); --query / --row where relevant
Every question ends with a CITE: line (function/file + artifact location) even when its artifacts are missing.
Nothing is invented: every value is read from a file under artifacts/ or data_checked/. If a file is missing you are told
which script to run. Copy the numbers by hand into your handwritten sheets - cite the function/file + artifact shown.
"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.config import ARTIFACTS, CHECKED, PACK

OUT: list[str] = []
def say(s=""): OUT.append(s); print(s)
def load(rel, how):
    p = ARTIFACTS / rel
    if not p.exists():
        say(f"  !! missing artifacts/{rel} - run: {how}"); return None
    return json.loads(p.read_text(encoding="utf-8"))

def q1(a):
    say("## Q1  PDF + page, source phrase, extracted text, meaning check")
    r = load("task1/task1_report.json", "python scripts/task1_run.py")
    if not r: return
    ref = {json.loads(l)["document_id"]: json.loads(l)["reference_text"] for l in open(PACK / "data/references/ocr_ground_truth.jsonl", encoding="utf-8")}
    for row in r["ocr_eval"]["rows"]:
        key = row["doc"]; ocr = row["ocr_text"]
        ids_ref = set(re.findall(r"[A-Z]{2,5}-\d{4}-\d+", ref[key])); ids_ocr = set(re.findall(r"[A-Z]{2,5}-\d{4}-\d+", ocr))
        say(f"- {key} (data/raw_pdfs/{'controlled_ocr_en_scan' if key.endswith('en') else 'controlled_ocr_hi_scan'}.pdf, page 1): method={row['method']}, CER(normalised)={row['cer_normalised']['cer']:.4f}, exact CER={row['cer_exact']['cer']:.4f}")
        say(f"    source phrase : {ref[key].splitlines()[3 if key.endswith('en') else 3]!r}")
        say(f"    extracted text: {ocr.splitlines()[3 if key.endswith('en') else 3]!r}")
        say(f"    code check    : vaidh/ner.py meaning_check -> meaning_preserved={row['meaning']['meaning_preserved']} (amounts, dates, NOT/नहीं); fallback native->OCR in vaidh/pdfio.py extract_page + text_quality")
        say(f"    reference IDs in source {sorted(ids_ref)} vs in OCR {sorted(ids_ocr)} -> {'OK' if ids_ref == ids_ocr else 'MISMATCH: meaning_check does not cover IDs - state this as a limitation, do not claim IDs were preserved'}")
    ic = ARTIFACTS / "task1/ocr_identifier_check.json"
    if ic.exists():
        for x in json.loads(ic.read_text(encoding="utf-8")):
            if "repairs" in x:
                say(f"- identifier check ({x['doc']}): before repair lost={x['identifiers_before']['lost']}, CER {x['cer_before']:.4f}; English-pass repair {x['repairs']} -> CER {x['cer_after']:.4f}, ids preserved={x['identifiers_after']['ids_preserved']}  [vaidh/ocrcheck.py identifier_check / repair_identifiers]")
    else:
        say("  (run python scripts/task1_ocr_identifiers.py for the identifier check + Hindi repair artifact)")
    for p in r["page_extraction"]:
        if p["page"] == 2:
            say(f"- Hindi Act page 2: native text rejected ({p['attempts'][0].get('reason')}) -> OCR accepted. Artifact: artifacts/task1/task1_report.json -> page_extraction")

def q2(a):
    say("## Q2  duplicate: compared values + decision; reference that still opens the original sentence")
    r = load("task1/task1_report.json", "python scripts/task1_run.py")
    if r:
        for x in r["ingest_log"]:
            if x.get("decision") in ("IDENTICAL_UPLOAD", "CORRECTED_COPY"):
                say(f"- {x['file']}: {x['decision']} -> {x['document_id']}@{x['version_id']}; similarity={x.get('similarity')}; {x['reason'][:150]}")
                for d in (x.get("diff") or [])[:4]: say(f"    diff: {d}")
    t = load("task4/review/review_report.json", "python scripts/task4_review.py")
    if t:
        old = t["old_citation_after_selecting_v2"]
        say(f"- after selecting the corrected reply (v2): old v1 link still opens: {' '.join(old['quote'].split())!r}; notice: {old['notice']}")
        say(f"    link (version-pinned): {t['evidence']['v1/amount_paid/reply']['uri']}   [vaidh/registry.py Registry.open_source]")

def q3(a):
    qid = a.query or "Q05"
    say(f"## Q3  {qid}: first document IDs per method + counts")
    r = load("task2/task2_report.json", "python scripts/task2_eval.py")
    if not r: return
    row = next(x for x in r["per_query"] if x["query_id"] == qid)
    say(f"- backend: {r['dense']['model']}")
    for m in ("sparse", "dense", "hybrid"):
        say(f"    {m:6s}: first doc {row[m]['top_docs'][0]}  (top3 {row[m]['top_docs'][:3]}; R@5={row[m]['recall@5']}, MRR@5={row[m]['mrr@5']}, relevant-doc rank={row[m]['first_relevant_doc_rank']})")
    say(f"    reference doc(s): {r['reference_docs'][qid]}")
    c = r["coverage"]; say(f"- indexed: {c['records_indexed']} records, {c['source_words_indexed']:,} words, {c['passages']} passages (Sparse and Dense identical)")

def q4(a):
    say("## Q4  graph path + off/on averages")
    r = load("task2/task2_report.json", "python scripts/task2_eval.py")
    if not r: return
    g = r["graph"]; cases = g["cases"]
    say(f"- graph records ({g['n_records']}): {', '.join(g['records'])}")
    for qid, c in cases.items():
        say(f"    {qid}: off R@5={c['graph_off']['recall@5']:.2f} MRR={c['graph_off']['mrr@5']:.2f} | on(slots) {c['graph_on_slots']['recall@5']:.2f}/{c['graph_on_slots']['mrr@5']:.2f} | on(equal RRF, ablation) {c['graph_on_rrf_equal_weight']['recall@5']:.2f}/{c['graph_on_rrf_equal_weight']['mrr@5']:.2f}")
    avg = lambda k, m: sum(c[k][m] for c in cases.values()) / len(cases)
    say(f"- AVERAGES over {list(cases)}: links off R@5 {avg('graph_off','recall@5'):.3f} MRR {avg('graph_off','mrr@5'):.3f}; links on R@5 {avg('graph_on_slots','recall@5'):.3f} MRR {avg('graph_on_slots','mrr@5'):.3f}")
    for qid, c in cases.items():
        if c.get("example_path"):
            say(f"- examined path ({qid}):")
            for s in c["example_path"]: say(f"    {s['from'][:44]} --{s['edge']}--> {s['to'][:44]}  [{s.get('document_id')} chars {s.get('start')}-{s.get('end')}, {s.get('confidence')}]  \"{' '.join(s['evidence'].split())[:90]}\"")
            break

def q5(a):
    say("## Q5  one hard-negative training row")
    p = CHECKED / "reranker_pairs.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    pick = (a.row - 1) if a.row else next(i for i, r in enumerate(rows) if r.get("negative_type") == "hard" and r["split"] == "train")
    r = rows[pick]
    say(f"- row number {pick + 1} of {len(rows)} in data_checked/reranker_pairs.jsonl (question {r['question_id']}, split {r['split']}, label {r['label']}, {r['negative_type']} negative, checked={r.get('checked')})")
    say(f"    passage source: {r['document_id']} chars {r['offset_start']}-{r['offset_end']}  (chunk {r['chunk_id']})")
    say(f"    label reason  : {r['reason']}")
    say(f"    question      : {r['question']}")
    say("- code check excluding public cases: vaidh/rerank.py validate_dataset() + public_blocklist() (train-split documents only, not a public reference doc, no 12-word overlap with any reference text, question not similar to a public question); called in scripts/task3_train.py; tests/test_rerank.py")
    hard = [i + 1 for i, x in enumerate(rows) if x.get("negative_type") == "hard"][:12]
    say(f"  (other hard-negative row numbers: {hard})")

def q6(a):
    qid = a.query or "Q05"
    say(f"## Q6  ablation (pointwise vs pairwise) + one document's rank for {qid}")
    r = load("task3/public_eval.json", "python scripts/task3_train.py && python scripts/task3_eval_public.py")
    if not r: return
    s = r["summary"]; say(f"- backend {r['dense_backend']}; preferred by validation: {r['preferred_by_validation']}")
    for o in ("hybrid_original", "pointwise", "pairwise"):
        say(f"    {o:16s} Recall@5={s[o]['mean_recall@5']:.3f}  MRR@5={s[o]['mean_mrr@5']:.3f}   (25%-overlap sensitivity: {s[o]['mean_recall@5_sens25']:.3f}/{s[o]['mean_mrr@5_sens25']:.3f})")
    say("    the ONE changed thing: training objective (pointwise logistic vs pairwise RankNet); features, data, L2 grid, optimiser identical (vaidh/rerank.py fit)")
    t2 = load("task2/task2_report.json", "python scripts/task2_eval.py")
    ref_docs = t2["reference_docs"][qid] if t2 else []
    preds = [json.loads(l) for l in open(ARTIFACTS / "task3/predictions_public.jsonl", encoding="utf-8")]
    for d in ref_docs:
        rows = [p for p in preds if p["query_id"] == qid and p["chunk_id"].startswith(d + ":")]
        if rows:
            say(f"- {qid}, document {d}: best passage rank Hybrid={min(p['hybrid_rank'] for p in rows)}, pointwise={min(p['pointwise_rank'] for p in rows)}, pairwise={min(p['pairwise_rank'] for p in rows)} (of a 20-passage pool)")
        else:
            say(f"- {qid}, document {d}: NOT in the Hybrid top-20 pool (a reranker cannot rescue it)")
    say("  artifact: artifacts/task3/predictions_public.jsonl, artifacts/task3/results.md, training_log.jsonl (validation runs)")

def q7(a):
    say("## Q7  fixed 28 March statement: original vs corrected evidence; stored missing date")
    r = load("task4/review/review_report.json", "python scripts/task4_review.py")
    if not r: return
    cf = r["claims"]["counterfactual"]
    say(f"- statement: {cf['statement']!r}")
    say(f"    with original reply v1 evidence  -> {cf['with_original_reply_v1']}  (C03)")
    say(f"    with corrected reply v2 evidence -> {cf['with_corrected_reply_v2']}  (C04) - {cf['why_changed']}")
    row = next(x for x in r["comparisons"]["v1"] if x["field"] == "payment_date")["petition"]
    say(f"- petition's missing date stored as: state={row['state']!r}, value={row['value']!r}, display={row['display']!r}  [vaidh/payments.py FieldValue; evidence = the document's own sentence: {' '.join(row['evidence']['text'].split())!r}]")
    say("  code: vaidh/claims.py ClaimChecker.check (category unsupported_by_changed_text); artifact artifacts/task4/review/review_report.json")

def q8(a):
    say("## Q8  what changed after fine-tuning; context example; changed decision / unassigned / missing deadline")
    r = load("meeting/meeting_eval.json", "python scripts/train_meeting.py")
    if r:
        i, f = r["initial_random_head"]["public_eval"], r["fine_tuned"]["public_eval"]
        say(f"- public_eval: initial macro-F1 {i['macro_f1']:.3f} / acc {i['accuracy']:.3f}  ->  fine-tuned macro-F1 {f['macro_f1']:.3f} / acc {f['accuracy']:.3f}; chosen lr {r['chosen_lr']}; model {r['architecture']}")
        for ci, cf in zip(i["per_class"], f["per_class"]):
            say(f"    {ci['label']:<21} F1 {ci['f1']:.2f} -> {cf['f1']:.2f}  (n={cf['support']})")
        pf = ARTIFACTS / "meeting/predictions_finetuned_public_eval.jsonl"; pi = ARTIFACTS / "meeting/predictions_initial_public_eval.jsonl"
        fin = {(x["meeting_id"], x["span_id"]): x for x in map(json.loads, open(pf, encoding="utf-8"))}; ini = {(x["meeting_id"], x["span_id"]): x for x in map(json.loads, open(pi, encoding="utf-8"))}
        for k, x in fin.items():
            if "demand letter" in x["text"].lower():
                say(f"- context example {k[1]}: {x['text']!r}  gold={x['gold']}  fine-tuned={x['pred']} ({x['confidence']:.2f})  initial={ini[k]['pred']}")
    say("- context rule: vaidh/meeting_data.py format_input: left 350 + right 150 transcript characters around the span, target marked [[ speaker: span ]]")
    say("  e.g. S036 'Could we send a demand letter tomorrow?' (RECOMMENDATION) vs S040 'We have not agreed to send a demand letter.' (DECISION, negative): same words, role depends on the neighbours")
    m = load("task4/matter-a/minutes.json", "python scripts/task4_minutes.py")
    if m:
        say(f"- minutes roles from: {m['role_source']}")
        for x in m["actions"]:
            if x["source"]["span_id"] in ("S033", "S043"):
                say(f"    {x['source']['span_id']}: owner={x['owner_display']!r}, deadline={x['deadline_display']!r}, depends_on={x['depends_on']!r}")
        say("    changed decision: vaidh/minutes.py link_later (CANCEL_CUE/REVISE_CUE, unique best overlap, else warning); Client A has none -> shown with tests/test_task4.py::test_cancelled_and_revised_work (synthetic) - say so")

def q9(a):
    say("## Q9  A's current reply date + old citation; B's invoice answer; enforcing code")
    r = load("task5/dependability_report.json", "python scripts/task5_dependability.py")
    if not r: return
    d = r["details"]; rev = d["revision"]
    say(f"- A: current reply date after selecting v2 = {rev['v2_date']} (before: {rev['v1_date']}); old citation still shows {rev['old_citation_quote']!r}; notice: {rev['notice']}")
    b = d["invoice_b"]
    say(f"- B asked about INV-2026-017: documents used {[x['document_id'] for x in b['documents_used']]}")
    for t in b["invoice_amounts"]: say(f"    invoice amount {t['invoice_amount']:,.0f} - {t['sentence'][:90]}")
    for p in b["payment_statements"]: say(f"    {p['document']} {p['field']}: {p['display']} ({p['stated_by']})")
    say("- code: vaidh/workspace.py (every method takes the scope; ScopedCache._path/get; get_transcript/minutes check requester) + vaidh/registry.py (_check_scope -> AccessDenied); tests/test_task5.py; artifact artifacts/task5/dependability_report.md (22 checks)")

def q10(a):
    say("## Q10  optimisation: before/after time, RAM, runs, quality check, keep/reject")
    p = sorted((ARTIFACTS / "task5").glob("measure_*.json"))
    if not p: say("  !! run: python scripts/task5_measure.py --passes 5 --scaling"); return
    r = json.loads(p[-1].read_text(encoding="utf-8"))
    say(f"- file {p[-1].name}; {r['hardware']['cpu']}, {r['hardware']['logical_cores']} cores, {r['hardware']['ram_gib']} GiB, GPU {r['hardware']['gpu']}; backend {r['dense_backend']} {r['dense_backend_note']}")
    for x in r["rows"]: say(f"    {x['label']}: {x['requests']} requests, mean {x['mean_ms']} ms, median {x['median_ms']} ms")
    say(f"- median speed-up B/A x{r['speedup_median']['B_vs_A']}, C/A x{r['speedup_median']['C_vs_A']}; RAM {r['memory_mib']}")
    say(f"- quality check: rankings identical={r['results_identical_rankings']}, features identical={r['results_identical_features']}, Recall@5/MRR@5 {r['quality']['baseline']} vs {r['quality']['optimised']}; client switch reuses nothing={r['client_switch_reuses_nothing']}")
    say("- keep: vaidh/fastpath.py QueryVectorCache (identical results, small RAM). Say C is a cache, helpful only for repeated questions.")

ALL = {"1": q1, "2": q2, "3": q3, "4": q4, "5": q5, "6": q6, "7": q7, "8": q8, "9": q9, "10": q10}
CITE = {
 "1": "vaidh/pdfio.py extract_page + text_quality; vaidh/ner.py meaning_check; vaidh/ocrcheck.py identifier_check | artifacts/task1/task1_report.json -> ocr_eval.rows, artifacts/task1/ocr_identifier_check.json",
 "2": "vaidh/registry.py Registry.ingest / open_source | artifacts/task1/task1_report.json -> ingest_log; artifacts/task5/dependability_report.json -> details.revision",
 "3": "vaidh/search.py SparseIndex / DenseIndex / rrf / SearchEngine.coverage | artifacts/task2/results.md (first document IDs), task2_report.json -> coverage",
 "4": "vaidh/graph.py LawGraph / GraphRetriever.expand; vaidh/search.py graph_mode | artifacts/task2/task2_report.json -> graph.cases, artifacts/task2/graph.json",
 "5": "vaidh/rerank.py validate_dataset / public_blocklist (called in scripts/task3_train.py) | data_checked/reranker_pairs.jsonl row N",
 "6": "vaidh/rerank.py fit (objective); scripts/task3_eval_public.py | artifacts/task3/results.md, public_eval.json, predictions_public.jsonl",
 "7": "vaidh/claims.py ClaimChecker.check; vaidh/payments.py FieldValue | artifacts/task4/review/review_report.json -> claims.counterfactual, comparisons",
 "8": "scripts/train_meeting.py; vaidh/meeting_data.py format_input; vaidh/minutes.py generate_minutes / link_later | artifacts/meeting/meeting_eval.json, predictions_*.jsonl, artifacts/task4/matter-a/minutes.json",
 "9": "vaidh/workspace.py Workspace / ScopedCache; vaidh/registry.py _check_scope (AccessDenied) | artifacts/task5/dependability_report.json -> details.revision, details.invoice_b",
 "10": "vaidh/fastpath.py QueryVectorCache; scripts/task5_measure.py | artifacts/task5/latency_*.md, measure_*.json",
}
ap = argparse.ArgumentParser(); ap.add_argument("which", help="1..10, q1..q10 or all"); ap.add_argument("--query"); ap.add_argument("--row", type=int)
a = ap.parse_args()
keys = list(ALL) if a.which == "all" else [a.which.lower().lstrip("q")]
for k in keys:
    if k not in ALL:
        sys.exit(f"unknown question {a.which!r}: use 1..10 or all")
    try:
        ALL[k](a)
    except Exception as e:                                   # one broken/missing artifact must not hide the other nine answers
        say(f"  !! could not read the facts for Q{k}: {type(e).__name__}: {e}")
    say(f"CITE: {CITE[k]}")
    say()
if a.which == "all":
    (ARTIFACTS / "answer_facts.md").write_text("\n".join(OUT), encoding="utf-8"); print("written artifacts/answer_facts.md")
