"""Task 3 - train and compare two rerankers, select on held-out families, then FREEZE both.

    python scripts/task3_train.py                 # real run (needs checked rows; neural dense embeddings)
    python scripts/task3_train.py --dense lsa --allow-unchecked     # offline dry run on unreviewed labels

Protocol
 1. Rows are split by `split` (whole case families held out for validation).
 2. For each objective (pointwise | pairwise) and each L2 strength, fit on TRAIN rows only; score VALIDATION by
    mean MRR@5 over held-out questions (tie-break: pairwise accuracy, then stronger regularisation).
 3. Preferred configuration = higher validation MRR@5 (tie -> pointwise). Public scores are never looked at here.
 4. Retrain BOTH configurations on ALL checked rows with their chosen L2, write the models and FROZEN.json
    (sha256 of models + dataset). task3_eval_public.py refuses to run if any hash changed.
"""
import argparse, datetime, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from vaidh import config
from vaidh.config import ARTIFACTS, CHECKED
from vaidh.corpus import load_documents, build_chunks
from vaidh.search import SearchEngine
from vaidh.rerank import (FEATURES, load_rows, validate_dataset, featurize, fit, evaluate_groups, sha256_file)

ap = argparse.ArgumentParser()
ap.add_argument("--dense", default="st", choices=["st", "lsa"])
ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
ap.add_argument("--allow-unchecked", action="store_true", help="dry run only; results are NOT valid evidence")
ap.add_argument("--l2-grid", default="0.01,0.1,1,10,100")
args = ap.parse_args()
OUT = ARTIFACTS / "task3"; (OUT / "models").mkdir(parents=True, exist_ok=True)
data_path = CHECKED / "reranker_pairs.jsonl"
rows = load_rows(data_path)
v = validate_dataset(rows, require_checked=not args.allow_unchecked)
(OUT / "dataset_report.json").write_text(json.dumps({**v, "data_file": str(data_path.name),
    "checking_method": "AI-suggested labels; each row's passage read in context by the student via scripts/task3_review.py "
                       "(row.checked, review_action, checked_at recorded)",
    "families_train": sorted({r["family_id"] for r in rows if r["split"] == "train"}),
    "families_validation": sorted({r["family_id"] for r in rows if r["split"] == "validation"})}, indent=1), encoding="utf-8")
if not v["ok"]:
    sys.exit("DATASET NOT VALID:\n" + "\n".join(v["errors"][:15] + v["requirement_gaps"]))
if args.allow_unchecked:
    print("!!! DRY RUN on unchecked labels - do not report or freeze these results as evidence !!!\n")

docs = load_documents(); chunks = build_chunks(docs)
cid2idx = {c.chunk_id: i for i, c in enumerate(chunks)}
eng = SearchEngine(docs, chunks, args.dense, args.model)
backend = f"{eng.dense.backend}:{eng.dense.model_name if eng.dense.backend == 'st' else 'lsa'}"
print("dense backend:", backend)
allmask = np.ones(len(chunks), dtype=bool)
featrow = {}                                   # (question_id, chunk_id) -> feature vector
for q in dict.fromkeys(r["question_id"] for r in rows):
    qs = [r for r in rows if r["question_id"] == q]
    F = featurize(eng, qs[0]["question"], [cid2idx[r["chunk_id"]] for r in qs], eng._relevance(qs[0]["question"], allmask))
    for r, f in zip(qs, F):
        featrow[(q, r["chunk_id"])] = f
def stack(sel):
    sel = sorted(sel, key=lambda r: r["question_id"])           # group rows of a question together
    X = np.vstack([featrow[(r["question_id"], r["chunk_id"])] for r in sel])
    return X, np.array([r["label"] for r in sel]), [r["question_id"] for r in sel], sel
tr = [r for r in rows if r["split"] == "train"]; va = [r for r in rows if r["split"] == "validation"]
Xtr, ytr, qtr, _ = stack(tr); Xva, yva, qva, rva = stack(va); Xall, yall, qall, _ = stack(rows)

grid = [float(x) for x in args.l2_grid.split(",")]
log = open(OUT / "training_log.jsonl", "w", encoding="utf-8")
best = {}
for obj in ("pointwise", "pairwise"):
    for l2 in grid:
        sc, info = fit(Xtr, ytr, qtr, obj, l2, backend)
        e_tr, e_va = evaluate_groups(sc, Xtr, ytr, qtr), evaluate_groups(sc, Xva, yva, qva)
        rec = {"objective": obj, "l2": l2, **info, "train_mrr@5": e_tr["mean_mrr@5"], "val_mrr@5": e_va["mean_mrr@5"],
               "val_recall@5": e_va["mean_recall@5"], "val_pairwise_acc": e_va["pairwise_accuracy"],
               "val_acc@0.5": e_va["accuracy@0.5"], "val_logloss": e_va["logloss"], "weights": dict(zip(FEATURES, map(float, sc.w)))}
        log.write(json.dumps(rec) + "\n"); print(f"{obj:9s} l2={l2:<6g} train MRR@5={rec['train_mrr@5']:.3f} | val MRR@5={rec['val_mrr@5']:.3f} pairAcc={rec['val_pairwise_acc']:.3f} acc@0.5={rec['val_acc@0.5']:.3f}")
        key = (rec["val_mrr@5"], rec["val_pairwise_acc"], l2)       # tie-break: pair accuracy, then larger l2
        if obj not in best or key > best[obj][0]:
            best[obj] = (key, l2, sc, e_va)
log.close()
pref = "pointwise" if best["pointwise"][0][:2] >= best["pairwise"][0][:2] else "pairwise"
selection = {"preferred_configuration": pref, "rule": "highest validation mean MRR@5, then pairwise accuracy; tie -> pointwise",
             "chosen": {o: {"l2": best[o][1], "val_mrr@5": best[o][3]["mean_mrr@5"], "val_recall@5": best[o][3]["mean_recall@5"],
                            "val_pairwise_acc": float(best[o][3]["pairwise_accuracy"])} for o in best},
             "validation_questions": sorted(set(qva)), "validation_is_small": f"{len(set(qva))} questions - differences below ~0.1 MRR are noise"}
print("\nPREFERRED (by validation):", pref, selection["chosen"])
with open(OUT / "validation_predictions.jsonl", "w", encoding="utf-8") as f:
    for obj in best:
        s = best[obj][2].score(Xva)
        for r, sc_ in zip(rva, s):
            f.write(json.dumps({"objective": obj, "question_id": r["question_id"], "chunk_id": r["chunk_id"], "label": r["label"], "score": float(sc_)}) + "\n")

# ---- retrain both on ALL rows with the chosen l2, then freeze
frozen = {"dense_backend": backend, "created": datetime.datetime.now().isoformat(timespec="seconds"),
          "dry_run_unchecked_labels": bool(args.allow_unchecked), "preferred": pref, "models": {}, "dataset_sha256": sha256_file(data_path)}
for obj in ("pointwise", "pairwise"):
    sc, info = fit(Xall, yall, qall, obj, best[obj][1], backend, meta={"trained_on_rows": len(yall), "dataset_sha256": frozen["dataset_sha256"]})
    p = OUT / "models" / f"reranker_{obj}.json"
    p.write_text(json.dumps(sc.to_json(), indent=1), encoding="utf-8")
    frozen["models"][obj] = {"file": p.name, "sha256": sha256_file(p), "l2": best[obj][1], **info}
(OUT / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
(OUT / "models" / "FROZEN.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
print("\nfrozen:", json.dumps({k: v["sha256"][:12] for k, v in frozen["models"].items()}), "| next: python scripts/task3_eval_public.py")
