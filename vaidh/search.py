"""Task 2 - Sparse / Dense / Hybrid search over ALL passages of all 244 records.

Design choices (explain these in the report / interview):
* Unit of retrieval = passage (chunk from vaidh.corpus), so every result has exact source offsets.
* Sparse  = Okapi BM25 (k1=1.5, b=0.75) implemented with scipy sparse matrices; light stemming.
* Dense   = sentence-transformer embeddings (default all-MiniLM-L6-v2, cosine). If that model cannot be
            downloaded, `backend="lsa"` (TF-IDF + truncated SVD) is a clearly-labelled offline fallback -
            it is a dense vector method but NOT a neural embedding; never report it as one.
* Hybrid  = Reciprocal Rank Fusion (k=60) of the Sparse and Dense top-POOL lists. RRF uses ranks, not raw
            scores, so BM25 scores (unbounded) and cosine scores (-1..1) need no calibration.
* Filters = court / decision_date_to (and from) / document_type are applied BEFORE ranking (a mask), so a
            filtered-out passage can never leak in through any method (including the graph).
            Rule for missing metadata: a non-null filter on a field whose value is null EXCLUDES the
            passage (we cannot verify it matches); a null filter never excludes anything.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from . import config
from .corpus import Chunk, build_chunks, load_documents
from .metrics import mrr_at_k, recall_at_k

INDEX_DIR = config.ARTIFACTS / "task2" / "index"

_STOP = set("""a an the of and or to in on at by for with from as is are was were be been being this that these those it its
which who whom whose what when where why how can could may might shall should would will do does did not no nor than then
there their they them he she his her we our you your i me my so such any all each other into over under upon also""".split())
_NEG = {"not", "no", "nor"}
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 6 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 5 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if (t not in _STOP or t in _NEG)]


def content_terms(text: str) -> list[str]:
    """Terms that carry topic (no negations/stopwords) - used for answer sufficiency + sentence scoring."""
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP and t not in _NEG]


# ------------------------------------------------------------------------------------------ filters
@dataclass
class Filters:
    court: str | None = None
    date_from: str | None = None  # YYYY-MM-DD inclusive
    date_to: str | None = None    # YYYY-MM-DD inclusive
    document_type: str | None = None

    @staticmethod
    def from_query(q: dict) -> "Filters":
        return Filters(q.get("court"), q.get("decision_date_from"), q.get("decision_date_to"), q.get("document_type"))

    def is_empty(self) -> bool:
        return not (self.court or self.date_from or self.date_to or self.document_type)

    def describe(self) -> str:
        parts = [f"{k}={v}" for k, v in (("court", self.court), ("date_from", self.date_from),
                                          ("date_to", self.date_to), ("document_type", self.document_type)) if v]
        return ", ".join(parts) or "none (null = no filter)"


def filter_mask(chunks: list[Chunk], f: Filters) -> tuple[np.ndarray, dict]:
    mask = np.ones(len(chunks), dtype=bool)
    report = {"filters": f.describe(), "excluded_by": {"court": 0, "date": 0, "document_type": 0},
              "excluded_missing_metadata": {"court": 0, "date": 0}, "excluded_docs_missing_metadata": set(),
              "excluded_later_decisions": 0}
    for i, c in enumerate(chunks):
        if f.document_type and c.document_type != f.document_type:
            mask[i] = False; report["excluded_by"]["document_type"] += 1; continue
        if f.court:
            if c.court is None:
                mask[i] = False; report["excluded_missing_metadata"]["court"] += 1
                report["excluded_docs_missing_metadata"].add(c.document_id); continue
            if c.court != f.court:
                mask[i] = False; report["excluded_by"]["court"] += 1; continue
        if f.date_from or f.date_to:
            if c.decision_date is None:
                mask[i] = False; report["excluded_missing_metadata"]["date"] += 1
                report["excluded_docs_missing_metadata"].add(c.document_id); continue
            if (f.date_to and c.decision_date > f.date_to) or (f.date_from and c.decision_date < f.date_from):
                mask[i] = False; report["excluded_by"]["date"] += 1
                if f.date_to and c.decision_date > f.date_to:
                    report["excluded_later_decisions"] += 1
    report["excluded_docs_missing_metadata"] = sorted(report["excluded_docs_missing_metadata"])
    report["passages_allowed"] = int(mask.sum())
    return mask, report


# ------------------------------------------------------------------------------------------ sparse
class SparseIndex:
    """Okapi BM25 over passages. BM25 weight of every (passage, term) is precomputed into a CSC matrix, so a
    query is just a sum of a few columns."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        vocab: dict[str, int] = {}
        rows, cols, vals, lens = [], [], [], []
        for i, t in enumerate(texts):
            toks = tokenize(t)
            lens.append(len(toks))
            counts: dict[int, int] = {}
            for w in toks:
                j = vocab.setdefault(w, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            rows.extend([i] * len(counts)); cols.extend(counts.keys()); vals.extend(counts.values())
        n = len(texts)
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
        dl = np.array(lens, dtype=np.float32)
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=len(vocab)).astype(np.float32)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avgdl)
        w = self.idf[tf.col] * tf.data * (k1 + 1) / denom
        self.W = sp.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape, dtype=np.float32)
        self.vocab, self.n = vocab, n

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for w in tokenize(query):
            j = self.vocab.get(w)
            if j is not None:
                s += self.W[:, j].toarray().ravel()
        return s


# ------------------------------------------------------------------------------------------ dense
QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
                "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}


class DenseIndex:
    def __init__(self, texts: list[str], backend: str = "st", model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 cache_key: str = "", batch_size: int = 32, lsa_dims: int = 256):
        self.backend, self.model_name = backend, model_name
        cache = INDEX_DIR / f"dense_{backend}_{hashlib.md5((model_name + cache_key).encode()).hexdigest()[:10]}.npy"
        self.build_seconds = 0.0
        if backend == "st":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.model.max_seq_length = 256
            if cache.exists():
                self.emb = np.load(cache)
            else:
                t = time.time()
                self.emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                             convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
                self.build_seconds = time.time() - t
                INDEX_DIR.mkdir(parents=True, exist_ok=True); np.save(cache, self.emb)
        elif backend == "lsa":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize
            t = time.time()
            self.tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.5, ngram_range=(1, 2),
                                         max_features=150_000, dtype=np.float32)
            X = self.tfidf.fit_transform(texts)
            self.svd = TruncatedSVD(lsa_dims, random_state=0)
            self.emb = normalize(self.svd.fit_transform(X)).astype(np.float32)
            self.build_seconds = time.time() - t
        else:
            raise ValueError(f"unknown dense backend {backend!r}")

    def scores(self, query: str) -> np.ndarray:
        if self.backend == "st":
            q = self.model.encode([QUERY_PREFIX.get(self.model_name, "") + query], normalize_embeddings=True,
                                  convert_to_numpy=True)[0]
        else:
            from sklearn.preprocessing import normalize
            q = normalize(self.svd.transform(self.tfidf.transform([query])))[0]
        return self.emb @ q.astype(np.float32)


# ------------------------------------------------------------------------------------------ engine
RRF_K = 60
POOL = 100  # depth of each list that enters fusion


def _top(scores: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
    s = np.where(mask, scores, -np.inf)
    n = min(n, int(mask.sum()))
    if n <= 0:
        return []
    idx = np.argpartition(-s, n - 1)[:n]
    idx = idx[np.argsort(-s[idx], kind="stable")]
    return [int(i) for i in idx if np.isfinite(s[i])]


def rrf(lists: dict[str, list[int]], weights: dict[str, float] | None = None, k: int = RRF_K) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for name, lst in lists.items():
        w = (weights or {}).get(name, 1.0)
        for r, i in enumerate(lst, 1):
            fused[i] = fused.get(i, 0.0) + w / (k + r)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Hit:
    idx: int
    score: float
    rank: int
    ranks: dict = field(default_factory=dict)   # rank inside each contributing list
    via_graph: bool = False
    path: list | None = None                    # graph path that retrieved it (if any)


class SearchEngine:
    def __init__(self, docs: list[dict], chunks: list[Chunk], dense_backend: str = "st",
                 dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.docs = {d["document_id"]: d for d in docs}
        self.chunks = chunks
        self.texts = [c.context_prefix() + ". " + c.text for c in chunks]
        t = time.time(); self.sparse = SparseIndex([c.context_prefix() + ". " + c.text for c in chunks])
        self.sparse_seconds = time.time() - t
        self.dense = DenseIndex(self.texts, dense_backend, dense_model,
                                cache_key=hashlib.md5("".join(c.chunk_id for c in chunks).encode()).hexdigest())
        self._mask_cache: dict = {}

    # ------------------------------------------------------------- coverage (UI: "244 records / 1,000,000 words")
    def coverage(self) -> dict:
        ids = {c.document_id for c in self.chunks}
        words = sum(self.docs[i]["word_count"] for i in ids)
        return {"records_indexed": len(ids), "records_in_library": len(self.docs),
                "source_words_indexed": words, "passages": len(self.chunks),
                "sparse": {"records": len(ids), "words": words, "vocab_terms": len(self.sparse.vocab)},
                "dense": {"records": len(ids), "words": words, "backend": self.dense.backend,
                          "model": self.dense.model_name if self.dense.backend == "st" else "tfidf+truncated-SVD (NOT a neural embedding)",
                          "dims": int(self.dense.emb.shape[1])}}

    def mask(self, f: Filters):
        key = (f.court, f.date_from, f.date_to, f.document_type)
        if key not in self._mask_cache:
            self._mask_cache[key] = filter_mask(self.chunks, f)
        return self._mask_cache[key]

    # ------------------------------------------------------------- search
    def search(self, query: str, method: str = "hybrid", k: int = 10, filters: Filters | None = None,
               graph=None, graph_mode: str = "slots", graph_keep: int = 3, graph_slots: int = 2) -> dict:
        """method: sparse | dense | hybrid.  graph: a GraphRetriever (None = graph off).
        graph_mode 'slots' (default): the base top `graph_keep` are untouched; the next `graph_slots` places go to
        graph passages (relevance-ordered, filter-respecting, not already shown). 'rrf': graph list fused as a 3rd
        ranking with equal weight - kept only for the ablation (it let graph passages displace correct hits)."""
        f = filters or Filters()
        mask, frep = self.mask(f)
        t0 = time.perf_counter()
        sp_list = _top(self.sparse.scores(query), mask, POOL) if method in ("sparse", "hybrid") else []
        de_list = _top(self.dense.scores(query), mask, POOL) if method in ("dense", "hybrid") else []
        if method == "sparse":
            fused = [(i, float(self.sparse.scores(query)[i])) for i in sp_list]
        elif method == "dense":
            ds = self.dense.scores(query); fused = [(i, float(ds[i])) for i in de_list]
        elif method == "hybrid":
            fused = rrf({"sparse": sp_list, "dense": de_list})
        else:
            raise ValueError(method)
        sr = {i: r for r, i in enumerate(sp_list, 1)}; dr = {i: r for r, i in enumerate(de_list, 1)}
        graph_info = None
        graph_hits: dict[int, tuple] = {}
        if graph is not None:
            seeds = [i for i, _ in fused[:5]]
            rel = self._relevance(query, mask)
            g_list, graph_hits, graph_info = graph.expand(query, seeds, mask, rel)
            base = [i for i, _ in fused]
            if graph_mode == "rrf":
                fused = rrf({"base": base, "graph": g_list}, {"base": 1.0, "graph": 1.0})
            else:
                bs = dict(fused)
                keep = base[:graph_keep]
                extra = [i for i in g_list if i not in keep][:graph_slots]
                order = keep + extra + [i for i in base if i not in keep and i not in extra]
                fused = [(i, bs.get(i, 0.0)) for i in order]
        hits = []
        for r, (i, s) in enumerate(fused[:max(k, 0)], 1):
            h = Hit(i, s, r, {"sparse": sr.get(i), "dense": dr.get(i)})
            if i in graph_hits:
                h.via_graph, h.path = True, graph_hits[i][1]
            hits.append(h)
        return {"method": method, "graph": graph is not None, "hits": hits, "filter_report": frep,
                "graph_info": graph_info, "seconds": time.perf_counter() - t0,
                "full_ranking": [i for i, _ in fused]}

    def _relevance(self, query: str, mask: np.ndarray) -> np.ndarray:
        """Fused Sparse+Dense RRF score for EVERY allowed passage (not only the top POOL)."""
        rel = np.zeros(len(self.chunks), dtype=np.float32)
        for sc in (self.sparse.scores(query), self.dense.scores(query)):
            order = np.argsort(-np.where(mask, sc, -np.inf), kind="stable")
            ranks = np.empty(len(order), dtype=np.int64); ranks[order] = np.arange(1, len(order) + 1)
            rel += 1.0 / (RRF_K + ranks)
        return np.where(mask, rel, 0.0)

    # ------------------------------------------------------------- presentation helpers
    def describe(self, h: Hit) -> dict:
        c = self.chunks[h.idx]; d = self.docs[c.document_id]
        src = ({"kind": "pdf", "pdf": d.get("original_pdf"), "pdf_page": c.pdf_page}
               if c.document_type == "statutory_extract" else {"kind": "text"})
        return {"rank": h.rank, "score": h.score, "chunk_id": c.chunk_id, "document_id": c.document_id, "title": c.title,
                "court": c.court, "decision_date": c.decision_date, "document_type": c.document_type,
                "start": c.start, "end": c.end, "text": c.text, "source": src, "ranks": h.ranks,
                "via_graph": h.via_graph, "graph_path": h.path}


# ------------------------------------------------------------------------------------------ evaluation
OVERLAP_MIN = 0.5


def matches_reference(chunk: Chunk, doc: dict, ref: dict, min_frac: float = OVERLAP_MIN) -> bool:
    """MATCHING RULE (fixed before any comparison; same for every method):
    a retrieved passage matches a reference iff (1) same document_id, (2) the indexed text is the same
    version as the reference (doc text_sha256 == reference text_sha256) and (3) the character overlap
    between passage and reference spans is >= 50% of the SHORTER of the two spans.
    Exact chunk boundaries are not required; a tiny overlap is not enough.
    `min_frac` is 0.5 for ALL headline numbers; 0.25 is only used for a clearly-labelled sensitivity column
    (a reference that straddles two chunks can fail 0.5 for both halves - a chunking artefact, not a ranking one)."""
    if chunk.document_id != ref["document_id"] or doc["text_sha256"] != ref["text_sha256"]:
        return False
    ov = min(chunk.end, ref["offset_end"]) - max(chunk.start, ref["offset_start"])
    if ov <= 0:
        return False
    return ov / min(chunk.end - chunk.start, ref["offset_end"] - ref["offset_start"]) >= min_frac


def load_eval() -> tuple[list[dict], dict[str, list[dict]]]:
    ev = config.DATA / "evaluation"
    qs = [json.loads(l) for l in open(ev / "retrieval_queries.jsonl", encoding="utf-8")]
    refs = {}
    for l in open(ev / "retrieval_reference_passages.jsonl", encoding="utf-8"):
        d = json.loads(l); refs[d["query_id"]] = d["relevant_passages"]
    return qs, refs


def score_ranking(engine: SearchEngine, ranking: list[int], refs: list[dict], k: int = 5,
                  min_frac: float = OVERLAP_MIN) -> dict:
    hits = []
    for i in ranking[:k]:
        c = engine.chunks[i]; doc = engine.docs[c.document_id]
        m = next((j for j, r in enumerate(refs) if matches_reference(c, doc, r, min_frac)), None)
        hits.append(m)
    top_docs = []
    for i in ranking:  # document-level order (deduplicated) for the "first document IDs" comparison
        d = engine.chunks[i].document_id
        if d not in top_docs:
            top_docs.append(d)
        if len(top_docs) == 5:
            break
    ref_docs = {r["document_id"] for r in refs}
    doc_rank = next((n for n, d in enumerate(top_docs, 1) if d in ref_docs), None)
    return {"recall@5": recall_at_k(hits, len(refs), k), "mrr@5": mrr_at_k(hits, k), "matched_refs": hits,
            "top_docs": top_docs, "first_relevant_doc_rank": doc_rank}


def passage_rank_of_ref(engine: SearchEngine, ranking: list[int], refs: list[dict]) -> int | None:
    """Rank (1-based, full list) of the first passage matching any reference - 'same document's rank'."""
    for n, i in enumerate(ranking, 1):
        c = engine.chunks[i]
        if any(matches_reference(c, engine.docs[c.document_id], r) for r in refs):
            return n
    return None
