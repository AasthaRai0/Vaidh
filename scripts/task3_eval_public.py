"""Task 3 - evaluate the two FROZEN rerankers on Task 2's ten public questions.

Same pool for everything: Hybrid top-20 (with each question's filters, graph OFF). We compare the first five
results of (a) Hybrid's original order, (b) pointwise reranker, (c) pairwise reranker.

    python scripts/task3_eval_public.py --dense st        # must match the backend used for training
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from vaidh.config import ARTIFACTS, CHECKED, DATA
from vaidh.corpus import load_documents, build_chunks
from vaidh.search import SearchEngine, Filters, load_eval, score_ranking, matches_reference
from vaidh.answer import derive_petition_question
from vaidh.pdfio import extract_page
from vaidh.rerank import Scorer, featurize, sha256_file

ap = argparse.ArgumentParser()
ap.add_argument("--dense", default="st", choices=["st", "lsa"]); ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
ap.add_argument("--allow-dry-run", action="store_true")
ap.add_argument("--pool", type=int, default=20)
args = ap.parse_args()
T3 = ARTIFACTS / "task3"; MD = T3 / "models"
frozen = json.loads((MD / "FROZEN.json").read_text(encoding="utf-8"))

# ---- refuse to evaluate anything that changed after freezing
bad = [n for n, m in frozen["models"].items() if sha256_file(MD / m["file"]) != m["sha256"]]
if bad or sha256_file(CHECKED / "reranker_pairs.jsonl") != frozen["dataset_sha256"]:
    sys.exit(f"REFUSING: models {bad or ''} or the training dataset changed after freezing. Retrain (task3_train.py) before public evaluation.")
if frozen["dry_run_unchecked_labels"] and not args.allow_dry_run:
    sys.exit("REFUSING: the frozen models were trained on UNCHECKED labels (dry run). Review the pairs and retrain.")
scorers = {n: Scorer.from_json(json.loads((MD / m["file"]).read_text(encoding="utf-8"))) for n, m in frozen["models"].items()}

docs = load_documents(); chunks = build_chunks(docs)
eng = SearchEngine(docs, chunks, args.dense, args.model)
backend = f"{eng.dense.backend}:{eng.dense.model_name if eng.dense.backend == 'st' else 'lsa'}"
if backend != frozen["dense_backend"]:
    sys.exit(f"REFUSING: models were trained with dense backend {frozen['dense_backend']!r} but this run uses {backend!r}.")

queries, refs = load_eval()
dq = derive_petition_question(extract_page(str(DATA / "matters/matter-a/petition.pdf"), 1, "en", "auto").text)
qtext = lambda q: dq["search_query"] if q["query_id"] == "Q10" else q["question"]     # same strings as Task 2

ORDERS = ["hybrid_original", "pointwise", "pairwise"]
per_q, agg = [], {o: {"r": [], "m": [], "r25": [], "m25": []} for o in ORDERS}
pred_f = open(T3 / "predictions_public.jsonl", "w", encoding="utf-8")
for q in queries:
    f = Filters.from_query(q); rf = refs[q["query_id"]]
    res = eng.search(qtext(q), "hybrid", k=args.pool, filters=f)
    pool = [h.idx for h in res["hits"]]                         # Hybrid order, up to 20 passages
    mask, _ = eng.mask(f)
    X = featurize(eng, qtext(q), pool, eng._relevance(qtext(q), mask))
    scores = {n: s.score(X) for n, s in scorers.items()}
    orders = {"hybrid_original": pool}
    for n, s in scores.items():
        orders[n] = [pool[i] for i in np.argsort(-s, kind="stable")]
    row = {"query_id": q["query_id"], "pool_size": len(pool),
           "pool_recall@20": score_ranking(eng, pool, rf, k=len(pool))["recall@5"]}      # ceiling: refs inside the pool
    for o in ORDERS:
        a, b = score_ranking(eng, orders[o], rf), score_ranking(eng, orders[o], rf, min_frac=0.25)
        row[o] = {"recall@5": a["recall@5"], "mrr@5": a["mrr@5"], "recall@5_sens25": b["recall@5"], "mrr@5_sens25": b["mrr@5"],
                  "top5": [chunks[i].chunk_id for i in orders[o][:5]]}
        agg[o]["r"].append(a["recall@5"]); agg[o]["m"].append(a["mrr@5"]); agg[o]["r25"].append(b["recall@5"]); agg[o]["m25"].append(b["mrr@5"])
    per_q.append(row)
    pos = {o: {i: r for r, i in enumerate(orders[o], 1)} for o in ORDERS}
    for k, i in enumerate(pool):
        c = chunks[i]
        hit = any(matches_reference(c, eng.docs[c.document_id], r) for r in rf)
        pred_f.write(json.dumps({"query_id": q["query_id"], "chunk_id": c.chunk_id, "matches_reference": hit,
                                 "hybrid_rank": pos["hybrid_original"][i], "pointwise_score": float(scores["pointwise"][k]),
                                 "pointwise_rank": pos["pointwise"][i], "pairwise_score": float(scores["pairwise"][k]),
                                 "pairwise_rank": pos["pairwise"][i]}) + "\n")
pred_f.close()
mean = lambda v: float(np.mean(v))
summary = {o: {"mean_recall@5": mean(agg[o]["r"]), "mean_mrr@5": mean(agg[o]["m"]),
               "mean_recall@5_sens25": mean(agg[o]["r25"]), "mean_mrr@5_sens25": mean(agg[o]["m25"])} for o in ORDERS}
report = {"preferred_by_validation": frozen["preferred"], "dense_backend": backend, "pool": f"Hybrid top-{args.pool}, filters on, graph off",
          "matching_rule": "same as Task 2 (>=50% overlap of shorter span; 25% sensitivity column)",
          "summary": summary, "per_question": per_q, "frozen": {n: m["sha256"] for n, m in frozen["models"].items()}}
(T3 / "public_eval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
L = [f"# Task 3 - public evaluation (frozen models; preferred by validation: **{frozen['preferred']}**)\n", f"Dense backend: `{backend}`. Pool: Hybrid top-{args.pool}.\n",
     "| Question | pool recall | Hybrid R@5 / MRR@5 | Pointwise | Pairwise |", "|---|---|---|---|---|"]
for r in per_q:
    L.append(f"| {r['query_id']} | {r['pool_recall@20']:.2f} | " + " | ".join(f"{r[o]['recall@5']:.2f} / {r[o]['mrr@5']:.2f}" for o in ORDERS) + " |")
L.append("| **mean** | | " + " | ".join(f"**{summary[o]['mean_recall@5']:.3f} / {summary[o]['mean_mrr@5']:.3f}**" for o in ORDERS) + " |")
L.append("| mean, 25% overlap (sensitivity) | | " + " | ".join(f"{summary[o]['mean_recall@5_sens25']:.3f} / {summary[o]['mean_mrr@5_sens25']:.3f}" for o in ORDERS) + " |")
(T3 / "results.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
