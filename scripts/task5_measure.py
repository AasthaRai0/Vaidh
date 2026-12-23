"""Task 5 - measure ONE search configuration before/after ONE change, on the same computer and requests.

Operation timed ("request"): Hybrid retrieval of the top 20 passages (court/date/type filters on, graph off)
over ALL 244 records / 1,000,000 words + extraction of the 9 reranker features for those 20 passages.
Requests: the ten public questions (Q10 uses the petition-derived question), repeated for --passes passes.
Change    : each question's Sparse/Dense score vectors are computed once per request (vaidh/fastpath.py)
            instead of 3 times (search, relevance prior, feature extraction).

    python scripts/task5_measure.py                      # neural dense backend (falls back to LSA loudly)
    python scripts/task5_measure.py --dense lsa --passes 5 --scaling
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from vaidh.config import ARTIFACTS, DATA
from vaidh.corpus import load_documents, build_chunks
from vaidh.search import SearchEngine, Filters, load_eval, score_ranking
from vaidh.answer import derive_petition_question
from vaidh.pdfio import extract_page
from vaidh.rerank import featurize
from vaidh.fastpath import QueryVectorCache
from vaidh.sysinfo import hardware, rss_mib, peak_rss_mib, summarize_ms

ap = argparse.ArgumentParser()
ap.add_argument("--dense", default="st", choices=["st", "lsa"]); ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
ap.add_argument("--passes", type=int, default=5); ap.add_argument("--scaling", action="store_true")
args = ap.parse_args()
OUT = ARTIFACTS / "task5"; OUT.mkdir(parents=True, exist_ok=True)

docs = load_documents(); chunks = build_chunks(docs)
rss0 = rss_mib()
t = time.perf_counter()
note = ""
try:
    eng = SearchEngine(docs, chunks, args.dense, args.model)
except Exception as e:
    if args.dense != "st": raise
    print(f"!!! neural dense unavailable ({type(e).__name__}); FALLING BACK to LSA - label results accordingly !!!")
    note = f"FALLBACK to LSA ({type(e).__name__})"; eng = SearchEngine(docs, chunks, "lsa", args.model)
build_s = time.perf_counter() - t
backend = f"{eng.dense.backend}:{eng.dense.model_name if eng.dense.backend == 'st' else 'tfidf+svd'}"
cov = eng.coverage()

queries, refs = load_eval()
dq = derive_petition_question(extract_page(str(DATA / "matters/matter-a/petition.pdf"), 1, "en", "auto").text)
qtext = lambda q: dq["search_query"] if q["query_id"] == "Q10" else q["question"]

def request(q):
    f = Filters.from_query(q); text = qtext(q)
    res = eng.search(text, "hybrid", k=20, filters=f)
    pool = [h.idx for h in res["hits"]]
    mask, _ = eng.mask(f)
    X = featurize(eng, text, pool, eng._relevance(text, mask))
    return res["full_ranking"], X

def run_passes(label, before_each=None, passes=args.passes):
    times, outputs = [], {}
    for p in range(passes):
        for q in queries:
            if before_each: before_each()
            t0 = time.perf_counter(); rank, X = request(q); times.append((time.perf_counter() - t0) * 1000)
            outputs[q["query_id"]] = (rank, X)
    return {"label": label, "requests": len(times), "passes": passes, **summarize_ms(times),
            "first_pass_mean_ms": round(float(np.mean(times[:len(queries)])), 2)}, outputs

for q in queries[:2]: request(q)                                    # warm BLAS/imports; excluded from every timing
# ---- A. baseline
rowA, outA = run_passes("A baseline (no reuse)")
rssA = rss_mib()
# ---- B/C. optimised
cache = QueryVectorCache(eng, max_items=256).enable()
class _Scope:                                                         # the request wrapper the app uses
    def __enter__(s): s.cm = cache.request("matter-a"); return s.cm.__enter__()
    def __exit__(s, *a): return s.cm.__exit__(*a)
orig_request = request
def request(q):                                                       # noqa: F811 - same function, now inside a request scope
    with cache.request("matter-a"):
        return orig_request(q)
rowB, outB = run_passes("B optimised, first-time requests (cache cleared before every request)", before_each=lambda: cache.clear())
cache.clear(); cache.hits = cache.misses = 0
rowC, outC = run_passes("C optimised, repeated requests (cache warm after first pass)")
cstats = cache.stats(); rssC = rss_mib()
# ---- equivalence + quality
same_rank = all(outA[k][0] == outB[k][0] == outC[k][0] for k in outA)
same_feat = all(np.array_equal(outA[k][1], outB[k][1]) and np.array_equal(outA[k][1], outC[k][1]) for k in outA)
Q = {q["query_id"]: q for q in queries}
def quality(out):
    r = [score_ranking(eng, out[k][0], refs[k]) for k in out]
    return {"mean_recall@5": float(np.mean([x["recall@5"] for x in r])), "mean_mrr@5": float(np.mean([x["mrr@5"] for x in r]))}
# ---- client-switch safety: the same question asked in client B must NOT reuse client A's vector
cache.clear(); cache.hits = cache.misses = 0
with cache.request("matter-a"): eng.search(qtext(queries[0]), "hybrid", k=5, filters=Filters.from_query(queries[0]))
m_a = cache.misses
with cache.request("matter-b"): eng.search(qtext(queries[0]), "hybrid", k=5, filters=Filters.from_query(queries[0]))
switch_ok = cache.misses > m_a                                        # B had to compute its own vectors
cache.disable()

report = {"operation": "Hybrid top-20 retrieval (filters on, graph off) + reranker feature extraction, ten public questions, full library",
          "hardware": hardware(), "processes": 1, "threads_note": "numpy/BLAS default threads; single Python process",
          "corpus": {"records": cov["records_indexed"], "words": cov["source_words_indexed"], "passages": cov["passages"]},
          "dense_backend": backend, "dense_backend_note": note, "units": "milliseconds per request (one question)",
          "index_build_seconds": round(build_s, 1), "rows": [rowA, rowB, rowC],
          "speedup_median": {"B_vs_A": round(rowA["median_ms"] / rowB["median_ms"], 2), "C_vs_A": round(rowA["median_ms"] / rowC["median_ms"], 2)},
          "results_identical_rankings": same_rank, "results_identical_features": same_feat,
          "quality": {"baseline": quality(outA), "optimised": quality(outC)},
          "memory_mib": {"rss_before_index": round(rss0, 1) if rss0 else None, "rss_after_baseline_runs": round(rssA, 1) if rssA else None,
                         "rss_after_cached_runs": round(rssC, 1) if rssC else None, "peak_rss": round(peak_rss_mib(), 1) if peak_rss_mib() else None,
                         "query_cache": cstats, "cache_mib": round(cstats["bytes"] / 2**20, 2)},
          "cache_use": {"cache_type": "in-memory query-vector memo, per client scope, LRU 256", "hits": cstats["hits"], "misses": cstats["misses"]},
          "client_switch_reuses_nothing": switch_ok}

# ---- scaling: how do build time / query time / RAM grow with corpus size?
if args.scaling:
    sc = []
    for frac in (0.25, 0.5, 1.0):
        sub_docs = docs[: max(1, int(len(docs) * frac))]; sub = build_chunks(sub_docs)
        r0 = rss_mib(); t = time.perf_counter()
        e = SearchEngine(sub_docs, sub, eng.dense.backend, args.model)
        build = time.perf_counter() - t
        times = []
        for _ in range(3):
            for q in queries:
                t0 = time.perf_counter(); e.search(qtext(q), "hybrid", k=20, filters=Filters.from_query(q)); times.append((time.perf_counter() - t0) * 1000)
        sp = []
        for q in queries:
            t0 = time.perf_counter(); e.sparse.scores(qtext(q)); sp.append((time.perf_counter() - t0) * 1000)
        de = []
        for q in queries:
            t0 = time.perf_counter(); e.dense.scores(qtext(q)); de.append((time.perf_counter() - t0) * 1000)
        sc.append({"fraction": frac, "passages": len(sub), "words": sum(d["word_count"] for d in sub_docs),
                   "sparse_build_s": round(e.sparse_seconds, 2), "dense_build_s": round(e.dense.build_seconds, 2), "total_build_s": round(build, 2),
                   "hybrid_median_ms": summarize_ms(times)["median_ms"], "sparse_query_ms": round(float(np.median(sp)), 2),
                   "dense_query_ms": round(float(np.median(de)), 2), "rss_mib": round(rss_mib(), 1) if rss_mib() else None,
                   "dense_matrix_mib": round(e.dense.emb.nbytes / 2**20, 1)})
        del e
    a, b = sc[0], sc[-1]; k = (b["passages"] / a["passages"])
    slope = lambda key: (b[key] - a[key]) / (b["words"] - a["words"])
    ext = {}
    for key in ("sparse_build_s", "dense_build_s", "hybrid_median_ms", "sparse_query_ms", "dense_query_ms"):
        ext[key] = round(max(b[key], b[key] + slope(key) * (10 * 1_000_000 - b["words"])), 1)   # linear guess to 10M words; never below the measured 100% value (a negative slope is noise)
    report["scaling"] = {"points": sc, "linear_extrapolation_to_10M_words": ext,
                         "note": "linear fit between the 25% and 100% points; a straight-line guess, not a measurement"}
(OUT / f"measure_{eng.dense.backend}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
L = [f"# Task 5 - search latency before/after ({backend}{' - ' + note if note else ''})", "",
     f"Operation: {report['operation']}.", f"Hardware: {report['hardware']['cpu']}, {report['hardware']['logical_cores']} logical cores, {report['hardware']['ram_gib']} GiB RAM, GPU: {report['hardware']['gpu']}; 1 process.",
     f"Corpus: {report['corpus']['records']} records, {report['corpus']['words']:,} words, {report['corpus']['passages']} passages. Index build: {report['index_build_seconds']} s. Units: ms per request.", "",
     "| Configuration | requests | mean ms | median ms | p90 ms | first-pass mean ms |", "|---|---|---|---|---|---|"]
for r in report["rows"]:
    L.append(f"| {r['label']} | {r['requests']} | {r['mean_ms']} | {r['median_ms']} | {r['p90_ms']} | {r['first_pass_mean_ms']} |")
L += ["", f"Median speed-up: B/A x{report['speedup_median']['B_vs_A']}, C/A x{report['speedup_median']['C_vs_A']}. Rankings identical: {same_rank}; features identical: {same_feat}.",
      f"Quality (Recall@5 / MRR@5 over the ten questions): baseline {report['quality']['baseline']['mean_recall@5']:.3f} / {report['quality']['baseline']['mean_mrr@5']:.3f}; optimised {report['quality']['optimised']['mean_recall@5']:.3f} / {report['quality']['optimised']['mean_mrr@5']:.3f}.",
      f"RAM (MiB): before index {report['memory_mib']['rss_before_index']}, after baseline {report['memory_mib']['rss_after_baseline_runs']}, after cached runs {report['memory_mib']['rss_after_cached_runs']}, peak {report['memory_mib']['peak_rss']}; cache holds {report['memory_mib']['cache_mib']} MiB.",
      f"Client switch reuses nothing: {switch_ok}."]
if args.scaling:
    L += ["", "## Growth", "", "| fraction | words | passages | sparse build s | dense build s | hybrid median ms | sparse query ms | dense query ms | RSS MiB |", "|---|---|---|---|---|---|---|---|---|"]
    for p in report["scaling"]["points"]:
        L.append(f"| {p['fraction']} | {p['words']:,} | {p['passages']} | {p['sparse_build_s']} | {p['dense_build_s']} | {p['hybrid_median_ms']} | {p['sparse_query_ms']} | {p['dense_query_ms']} | {p['rss_mib']} |")
    L.append(f"\nLinear extrapolation to 10M words: {report['scaling']['linear_extrapolation_to_10M_words']}")
(OUT / f"latency_{eng.dense.backend}.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
