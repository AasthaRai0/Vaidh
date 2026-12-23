"""Task 2 end-to-end: coverage, Sparse/Dense/Hybrid on Q01-Q10, filters, cited answers, graph off/on.

    python scripts/task2_eval.py                   # neural dense (downloads all-MiniLM-L6-v2 once; falls back to LSA loudly)
    python scripts/task2_eval.py --dense lsa       # offline TF-IDF+SVD stand-in (NOT a neural embedding)
    python scripts/task2_eval.py --model BAAI/bge-small-en-v1.5
Writes artifacts/task2/*.json and results.md
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import config
from vaidh.config import DATA, PACK, ARTIFACTS
from vaidh.corpus import load_documents, build_chunks
from vaidh.search import SearchEngine, Filters, load_eval, score_ranking, passage_rank_of_ref
from vaidh.answer import derive_petition_question, build_answer, format_answer
from vaidh.graph import LawGraph, GraphRetriever
from vaidh.pdfio import extract_page

ap = argparse.ArgumentParser()
ap.add_argument("--dense", default="st", choices=["st", "lsa"])
ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
args = ap.parse_args()
OUT = ARTIFACTS / "task2"; OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["sparse", "dense", "hybrid"]

docs = load_documents(); chunks = build_chunks(docs)
t = time.time()
backend_note = ""
try:
    eng = SearchEngine(docs, chunks, args.dense, args.model)
except Exception as e:
    if args.dense == "st":
        print(f"\n!!! neural dense model unavailable ({type(e).__name__}: {e})\n!!! FALLING BACK to LSA - do NOT report these Dense numbers as embedding results.\n")
        backend_note = f"FALLBACK to LSA because neural model failed: {type(e).__name__}"
        eng = SearchEngine(docs, chunks, "lsa", args.model)
    else:
        raise
build_seconds = time.time() - t
cov = eng.coverage(); cov["build_seconds_total"] = round(build_seconds, 1)
cov["sparse_build_seconds"] = round(eng.sparse_seconds, 1); cov["dense_build_seconds"] = round(eng.dense.build_seconds, 1)
cov["dense_backend_note"] = backend_note
print(json.dumps(cov, indent=1))

queries, refs = load_eval()
petition_text = extract_page(str(DATA / "matters/matter-a/petition.pdf"), 1, "en", "auto").text
dq = derive_petition_question(petition_text)

def qtext(q):  # Q10 searches with the question derived from the uploaded petition (same string for all methods)
    return dq["search_query"] if q["query_id"] == "Q10" else q["question"]

# ---------------------------------------------------------------- 1. retrieval table
rows, per_method = [], {m: {"r": [], "m": [], "r_s": [], "m_s": []} for m in METHODS}
lat = {m: [] for m in METHODS}
for q in queries:
    f = Filters.from_query(q); rf = refs[q["query_id"]]
    row = {"query_id": q["query_id"], "filters": f.describe(), "query_text": qtext(q)}
    for m in METHODS:
        res = eng.search(qtext(q), m, k=10, filters=f); lat[m].append(res["seconds"])
        s = score_ranking(eng, res["full_ranking"], rf); s2 = score_ranking(eng, res["full_ranking"], rf, min_frac=0.25)
        row[m] = {"recall@5": s["recall@5"], "mrr@5": s["mrr@5"], "recall@5_sensitivity_25pct": s2["recall@5"],
                  "mrr@5_sensitivity_25pct": s2["mrr@5"], "top_docs": s["top_docs"],
                  "first_relevant_doc_rank": s["first_relevant_doc_rank"],
                  "first_matching_passage_rank": passage_rank_of_ref(eng, res["full_ranking"], rf)}
        per_method[m]["r"].append(s["recall@5"]); per_method[m]["m"].append(s["mrr@5"])
        per_method[m]["r_s"].append(s2["recall@5"]); per_method[m]["m_s"].append(s2["mrr@5"])
    row["filter_report"] = eng.search(qtext(q), "hybrid", k=1, filters=f)["filter_report"]
    rows.append(row)
avg = lambda v: sum(v) / len(v)
summary = {m: {"mean_recall@5": avg(d["r"]), "mean_mrr@5": avg(d["m"]),
               "mean_recall@5_sensitivity_25pct": avg(d["r_s"]), "mean_mrr@5_sensitivity_25pct": avg(d["m_s"]),
               "mean_latency_ms": 1000 * avg(lat[m])} for m, d in per_method.items()}
reference_docs = {qid: [r["document_id"] for r in rs] for qid, rs in refs.items()}

# ---------------------------------------------------------------- 2. filter guard checks
guards = []
for q in queries:
    f = Filters.from_query(q)
    for m in METHODS:
        for h in eng.search(qtext(q), m, k=10, filters=f)["hits"]:
            c = eng.chunks[h.idx]
            ok = ((not f.court or c.court == f.court) and (not f.date_to or (c.decision_date and c.decision_date <= f.date_to))
                  and (not f.document_type or c.document_type == f.document_type))
            if not ok:
                guards.append({"query": q["query_id"], "method": m, "chunk": c.chunk_id})
q01 = next(q for q in queries if q["query_id"] == "Q01")
nof = eng.search(q01["question"], "hybrid", k=10, filters=Filters(court=q01["court"]))["hits"]
filter_demo = {"query": "Q01", "guard_violations": guards,
               "hits_decided_after_2005_with_court_filter_only": sum(1 for h in nof if (eng.chunks[h.idx].decision_date or "") > "2005-12-31"),
               "hits_decided_after_2005_with_full_filter": 0 if not guards else "see guard_violations",
               "missing_metadata_policy": "non-null filter + null metadata => excluded; null filter never excludes (Q09 keeps the statute)",
               "q09_statute_passages_allowed": next(r["filter_report"]["passages_allowed"] for r in rows if r["query_id"] == "Q09"),
               "q01_docs_excluded_for_missing_metadata": next(r["filter_report"]["excluded_docs_missing_metadata"] for r in rows if r["query_id"] == "Q01")}

# ---------------------------------------------------------------- 3. cited answers (hybrid)
answers = {}
for q in queries:
    f = Filters.from_query(q)
    hits = [eng.describe(h) for h in eng.search(qtext(q), "hybrid", k=6, filters=f)["hits"]]
    if q["query_id"] == "Q10":
        ch_ = [eng.describe(h) for h in eng.search(dq["counter_query"], "hybrid", k=6, filters=f)["hits"]]
        a = build_answer(eng, qtext(q), hits, petition=True, counter_hits=ch_, counter_query=dq["counter_query"])
    else:
        a = build_answer(eng, qtext(q), hits)
    answers[q["query_id"]] = a
oos = "What is the capital gains tax rate on cryptocurrency mining income?"
oos_hits = [eng.describe(h) for h in eng.search(oos, "hybrid", k=6, filters=Filters(court="Supreme Court of India"))["hits"]]
answers["OUT_OF_SCOPE_EXAMPLE"] = build_answer(eng, oos, oos_hits)

# ---------------------------------------------------------------- 4. graph
Q = {q["query_id"]: q for q in queries}
GRAPH_CASES = ["Q01", "Q03", "Q09"]
rec = []
for qid in GRAPH_CASES:
    rec += [r["document_id"] for r in refs[qid] if r["document_id"] not in rec]
for qid in GRAPH_CASES:
    for m in METHODS:
        for i in eng.search(qtext(Q[qid]), m, k=40, filters=Filters.from_query(Q[qid]))["full_ranking"][:40]:
            d = eng.chunks[i].document_id
            if d not in rec:
                rec.append(d)
rec = [d for d in rec if d != "statute-contract-extract"][:12] + ["statute-contract-extract"]
graph = LawGraph(eng, rec); gr = GraphRetriever(graph)
graph_report = {"records": rec, "n_records": len(rec), "summary": graph.summary(), "cases": {}}
(OUT / "graph.json").write_text(json.dumps(graph.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
for qid in GRAPH_CASES:
    q = Q[qid]; f = Filters.from_query(q); rf = refs[qid]
    case = {}
    for name, kw in [("graph_off", {}), ("graph_on_slots", {"graph": gr}), ("graph_on_rrf_equal_weight", {"graph": gr, "graph_mode": "rrf"})]:
        r = eng.search(qtext(q), "hybrid", k=10, filters=f, **kw)
        s = score_ranking(eng, r["full_ranking"], rf)
        case[name] = {"recall@5": s["recall@5"], "mrr@5": s["mrr@5"], "top5": [
            {"doc": eng.chunks[h.idx].document_id, "start": eng.chunks[h.idx].start, "via_graph": h.via_graph} for h in r["hits"][:5]]}
        if name == "graph_on_slots":
            gh = [h for h in r["hits"] if h.via_graph]
            case["graph_info"] = {"nodes_used": r["graph_info"]["nodes_used"], "notes": r["graph_info"]["notes"],
                                  "blocked_by_filter": r["graph_info"]["blocked_by_filter"][:5],
                                  "n_blocked_by_filter": len(r["graph_info"]["blocked_by_filter"])}
            case["example_path"] = gh[0].path if gh else None
            hits = [eng.describe(h) for h in r["hits"][:6]]
            case["answer_graph_on"] = build_answer(eng, qtext(q), hits)
    off_hits = [eng.describe(h) for h in eng.search(qtext(q), "hybrid", k=6, filters=f)["hits"]]
    case["answer_graph_off"] = build_answer(eng, qtext(q), off_hits)
    graph_report["cases"][qid] = case

report = {"dense": cov["dense"], "coverage": cov, "matching_rule": "same document_id & text_sha256; overlap >= 50% of the shorter of passage/reference span (sensitivity column: 25%)",
          "petition_derivation": dq, "summary": summary, "per_query": rows, "reference_docs": reference_docs,
          "filter_checks": filter_demo, "graph": graph_report}
(OUT / "task2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
(OUT / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

# ---------------------------------------------------------------- 5. human-readable results.md
L = [f"# Task 2 results\n\nDense backend: **{cov['dense']['model']}** {backend_note}\n",
     f"Coverage: {cov['records_indexed']}/{cov['records_in_library']} records, {cov['source_words_indexed']:,} words, {cov['passages']} passages (Sparse, Dense and Hybrid all index the same passages).\n",
     "## Retrieval (strict 50% overlap rule)\n", "| Query | Sparse R@5 / MRR@5 | Dense R@5 / MRR@5 | Hybrid R@5 / MRR@5 |", "|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['query_id']} | " + " | ".join(f"{r[m]['recall@5']:.2f} / {r[m]['mrr@5']:.2f}" for m in METHODS) + " |")
L.append("| **mean** | " + " | ".join(f"**{summary[m]['mean_recall@5']:.3f} / {summary[m]['mean_mrr@5']:.3f}**" for m in METHODS) + " |")
L.append("| mean, 25% overlap (sensitivity only) | " + " | ".join(f"{summary[m]['mean_recall@5_sensitivity_25pct']:.3f} / {summary[m]['mean_mrr@5_sensitivity_25pct']:.3f}" for m in METHODS) + " |")
L += ["", "## First document IDs (top 3 documents per method)", "", "| Query | Reference doc(s) | Sparse | Dense | Hybrid |", "|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['query_id']} | {', '.join(reference_docs[r['query_id']])} | " + " | ".join(", ".join(r[m]["top_docs"][:3]) for m in METHODS) + " |")
L += ["", "## Graph off / on (Hybrid)", "", "| Case | off R@5/MRR@5 | on (guarded slots) | on (equal-weight RRF, ablation) |", "|---|---|---|---|"]
for qid, c in graph_report["cases"].items():
    L.append(f"| {qid} | " + " | ".join(f"{c[k]['recall@5']:.2f} / {c[k]['mrr@5']:.2f}" for k in ("graph_off", "graph_on_slots", "graph_on_rrf_equal_weight")) + " |")
(OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
print("\nfilter guard violations:", len(guards), "| graph records:", len(rec), json.dumps(graph.summary()))
