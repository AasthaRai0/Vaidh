"""Task 3 - checked training pairs, leakage guards, and a small trainable passage reranker.

WHAT IS LEARNED: a scoring function s(question, passage) over 9 interpretable features (dense cosine, BM25,
idf-weighted term coverage, bigram coverage, rare-term coverage, section-number match/miss, length, retrieval
prior). Dense embeddings stay FIXED (pretrained); only the weights over the features are trained. Sorting by s
gives the reranked order.

TWO CONFIGURATIONS (the ablation changes ONE thing - the training objective - everything else is identical):
  pointwise : logistic loss on each (question, passage, label) row           ("is this passage relevant?")
  pairwise  : RankNet loss on (relevant, irrelevant) pairs of the same question ("is A above B?")

Why 9 features and a linear scorer and not a fine-tuned cross-encoder: with ~90 checked rows a 22M-parameter
network would memorise; a 10-weight model can be inspected, explained in an interview, and trains in
milliseconds on CPU. Limitation: it cannot read the passage - it only re-weights evidence the retriever
already computed (so it can fix *ordering* mistakes caused by e.g. lexical coincidences, not semantic ones).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import config
from .search import RRF_K, SearchEngine, content_terms, tokenize

FEATURES = ["dense_cos", "bm25_norm", "idf_cov", "bigram_cov", "rare_cov", "sec_match", "sec_miss",
            "log_len", "retrieval_prior"]
_SEC = re.compile(r"\b(?:[Ss]ections?|[Ss]ec\.|[Ss]s?\.)\s*(\d{1,3}[A-Z]?)\b")
_HEAD = re.compile(r"(?m)^[ \t]*(\d{1,3}[A-Z]?)\.[ \t]*[A-Z]")   # statute headings: '74. Compensation for breach...'



# ------------------------------------------------------------------------------------------ dataset
def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def save_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _shingles(text: str, n: int = 12) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def public_blocklist() -> dict:
    """Everything that must stay out of training: public questions, their reference passages and documents."""
    ev = config.DATA / "evaluation"
    qs = [json.loads(l) for l in open(ev / "retrieval_queries.jsonl", encoding="utf-8")]
    refs = [json.loads(l) for l in open(ev / "retrieval_reference_passages.jsonl", encoding="utf-8")]
    ref_docs, ref_text = set(), []
    for r in refs:
        for p in r["relevant_passages"]:
            ref_docs.add(p["document_id"]); ref_text.append(p["exact_text"])
    splits = {}
    for l in open(config.DATA / "clean_corpus" / "splits.jsonl", encoding="utf-8"):
        d = json.loads(l); splits[d["document_id"]] = d
    return {"questions": [q["question"] for q in qs], "ref_docs": ref_docs,
            "ref_shingles": set().union(*[_shingles(t) for t in ref_text]), "splits": splits}


def _jaccard(a: str, b: str) -> float:
    x, y = set(content_terms(a)), set(content_terms(b))
    return len(x & y) / max(1, len(x | y))


def validate_dataset(rows: list[dict], require_checked: bool = False) -> dict:
    """Hard checks. Returns {'ok': bool, 'errors': [...], 'stats': {...}}. Never silently fixes anything."""
    bl = public_blocklist()
    errors: list[str] = []
    seen = set()
    by_q: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["question_id"], r["chunk_id"])
        if key in seen:
            errors.append(f"duplicate row {key}")
        seen.add(key)
        by_q[r["question_id"]].append(r)
        if r["label"] not in (0, 1):
            errors.append(f"{key}: label must be 0/1")
        sp = bl["splits"].get(r["document_id"], {}).get("split")
        if sp != "train":
            errors.append(f"{key}: document split is {sp!r}, must be 'train' (dev/public/reference documents are off limits)")
        if r["document_id"] in bl["ref_docs"]:
            errors.append(f"{key}: document is a public reference document")
        if _shingles(r["passage"]) & bl["ref_shingles"]:
            errors.append(f"{key}: passage quotes text from a public reference passage (12-word overlap)")
        if max(_jaccard(r["question"], q) for q in bl["questions"]) >= 0.5:
            errors.append(f"{r['question_id']}: question too similar to a public question")
        if not r.get("reason"):
            errors.append(f"{key}: missing reason")
        if require_checked and not r.get("checked"):
            errors.append(f"{key}: not human-checked yet (run scripts/task3_review.py)")
    fam_split: dict[str, set] = defaultdict(set)
    chunk_split: dict[str, set] = defaultdict(set)
    for q, rs in by_q.items():
        labels = {r["label"] for r in rs}
        if labels != {0, 1}:
            errors.append(f"{q}: needs both relevant and irrelevant passages")
        if not any(r.get("negative_type") == "hard" for r in rs):
            errors.append(f"{q}: needs at least one hard negative")
        if len({r["split"] for r in rs}) != 1 or len({r["family_id"] for r in rs}) != 1:
            errors.append(f"{q}: question must belong to ONE family and ONE split")
        fam_split[rs[0]["family_id"]].add(rs[0]["split"])
        for r in rs:
            chunk_split[r["chunk_id"]].add(r["split"])
    val_fams = {rs[0]["family_id"] for rs in by_q.values() if rs[0]["split"] == "validation"}
    for r in rows:
        if r["split"] == "train" and r.get("passage_family_id", r["family_id"]) in val_fams:
            errors.append(f"({r['question_id']}, {r['chunk_id']}): a held-out validation family's text is used in TRAINING rows")
    for fam, s in fam_split.items():
        if len(s) > 1:
            errors.append(f"family {fam} appears in both splits {s} (family leakage)")
    for c, s in chunk_split.items():
        if len(s) > 1:
            errors.append(f"passage {c} used in both train and validation rows")
    tq = {q for q, rs in by_q.items() if rs[0]["split"] == "train"}
    vq = {q for q, rs in by_q.items() if rs[0]["split"] == "validation"}
    tf = {rs[0]["family_id"] for q, rs in by_q.items() if q in tq}
    vf = {rs[0]["family_id"] for q, rs in by_q.items() if q in vq}
    stats = {"rows": len(rows), "questions": len(by_q), "train_questions": len(tq), "validation_questions": len(vq),
             "train_families": len(tf), "validation_families": len(vf),
             "relevant_rows": sum(r["label"] for r in rows), "irrelevant_rows": sum(1 - r["label"] for r in rows),
             "hard_negatives": sum(r.get("negative_type") == "hard" for r in rows),
             "checked_rows": sum(bool(r.get("checked")) for r in rows)}
    req = []
    if stats["rows"] < 60: req.append("need >= 60 rows")
    if stats["questions"] < 10: req.append("need >= 10 questions")
    if stats["train_families"] < 5: req.append("need questions from >= 5 train families")
    if stats["validation_questions"] < 3 or stats["validation_families"] < 2:
        req.append("need >= 3 validation questions from >= 2 held-out families")
    return {"ok": not errors and not req, "errors": errors, "requirement_gaps": req, "stats": stats}


# ------------------------------------------------------------------------------------------ features
def _bigrams(terms: list[str]) -> set[tuple]:
    return set(zip(terms, terms[1:]))


def featurize(engine: SearchEngine, question: str, chunk_idx: list[int], rel: np.ndarray | None = None) -> np.ndarray:
    """One row of FEATURES per passage. All features are absolute (no per-pool normalisation), so a pool of 5
    labelled rows and a pool of 20 retrieved candidates are scored on the same scale."""
    sp = engine.sparse
    q_terms = content_terms(question)
    q_set = set(q_terms)
    known = [t for t in q_set if t in sp.vocab]
    idf = {t: float(sp.idf[sp.vocab[t]]) for t in known}
    tot = sum(idf.values()) or 1.0
    rare = sorted(known, key=lambda t: -idf[t])[:3]
    rare_tot = sum(idf[t] for t in rare) or 1.0
    q_bi = _bigrams(q_terms)
    secs = set(_SEC.findall(question))
    bm = sp.scores(question)
    de = engine.dense.scores(question)
    if rel is None:
        rel = engine._relevance(question, np.ones(len(engine.chunks), dtype=bool))
    rows = []
    for i in chunk_idx:
        c = engine.chunks[i]
        p_terms = content_terms(c.text)
        p_set = set(p_terms)
        p_secs = set(_SEC.findall(c.text))
        if c.document_type == "statutory_extract":     # a statute passage that DEFINES section N says '74.', not 'Section 74'
            p_secs |= set(_HEAD.findall(c.text))
        sec_hit = bool(secs & p_secs)
        rows.append([
            float(de[i]),
            float(bm[i]) / (tot * (sp.k1 + 1)),
            sum(idf[t] for t in known if t in p_set) / tot,
            (len(q_bi & _bigrams(p_terms)) / len(q_bi)) if q_bi else 0.0,
            sum(idf[t] for t in rare if t in p_set) / rare_tot,
            1.0 if sec_hit else 0.0,
            1.0 if (secs and not sec_hit) else 0.0,
            math.log(max(c.word_count, 1)),
            float(rel[i]) * (RRF_K + 1) / 2.0,   # 1.0 = rank 1 in both lists
        ])
    return np.asarray(rows, dtype=np.float64)


# ------------------------------------------------------------------------------------------ model
class Scorer:
    """Linear scorer s = ((x - mean) / std) . w + b ; fully described by a small JSON file."""

    def __init__(self, w, b, mean, std, objective: str, l2: float, backend: str, meta: dict | None = None):
        self.w, self.b, self.mean, self.std = np.asarray(w), float(b), np.asarray(mean), np.asarray(std)
        self.objective, self.l2, self.backend, self.meta = objective, l2, backend, meta or {}

    def score(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std) @ self.w + self.b

    def to_json(self) -> dict:
        return {"features": FEATURES, "w": self.w.tolist(), "b": self.b, "mean": self.mean.tolist(),
                "std": self.std.tolist(), "objective": self.objective, "l2": self.l2,
                "dense_backend": self.backend, "meta": self.meta}

    @staticmethod
    def from_json(d: dict) -> "Scorer":
        assert d["features"] == FEATURES, "feature set changed since this model was trained"
        return Scorer(d["w"], d["b"], d["mean"], d["std"], d["objective"], d["l2"], d["dense_backend"], d.get("meta"))


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit(X: np.ndarray, y: np.ndarray, qid: list[str], objective: str, l2: float, backend: str,
        meta: dict | None = None) -> tuple[Scorer, dict]:
    """objective: 'pointwise' | 'pairwise'. Deterministic (L-BFGS, zero init, no randomness)."""
    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-9, 1.0, std)
    Z = (X - mean) / std
    d = Z.shape[1]
    if objective == "pointwise":
        pos_w = 1.0
        def f(theta):
            w, b = theta[:d], theta[d]
            s = Z @ w + b
            p = _sigmoid(s)
            loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + 0.5 * l2 * (w @ w) / len(y) * 10
            g = (p - y) / len(y)
            return loss, np.concatenate([Z.T @ g + l2 * w / len(y) * 10, [g.sum()]])
    elif objective == "pairwise":
        pairs = []
        groups = defaultdict(list)
        for i, q in enumerate(qid):
            groups[q].append(i)
        for idx in groups.values():
            pos = [i for i in idx if y[i] == 1]; neg = [i for i in idx if y[i] == 0]
            pairs += [(p, n) for p in pos for n in neg]
        P = np.array(pairs)
        D = Z[P[:, 0]] - Z[P[:, 1]]
        def f(theta):
            w = theta[:d]
            m = D @ w
            loss = np.mean(np.logaddexp(0, -m)) + 0.5 * l2 * (w @ w) / len(P) * 10
            g = -_sigmoid(-m) / len(P)
            return loss, np.concatenate([D.T @ g + l2 * w / len(P) * 10, [0.0]])
    else:
        raise ValueError(objective)
    res = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    sc = Scorer(res.x[:d], res.x[d], mean, std, objective, l2, backend, meta)
    return sc, {"final_loss": float(res.fun), "iterations": int(res.nit), "converged": bool(res.success)}


# ------------------------------------------------------------------------------------------ metrics
def mrr_recall_at_5(scores: np.ndarray, labels: np.ndarray, k: int = 5) -> tuple[float, float]:
    """Rank candidates of ONE question by score (ties broken pessimistically: irrelevant first)."""
    order = np.lexsort((labels, -scores))   # primary: score desc ; ties: label asc (worst case for us)
    top = labels[order][:k]
    rr = 0.0
    for r, l in enumerate(top, 1):
        if l == 1:
            rr = 1.0 / r
            break
    return rr, float(top.sum() / max(1, labels.sum()))


def evaluate_groups(scorer: Scorer, X: np.ndarray, y: np.ndarray, qid: list[str]) -> dict:
    s = scorer.score(X)
    groups = defaultdict(list)
    for i, q in enumerate(qid):
        groups[q].append(i)
    per_q, pair_ok, pair_n = {}, 0, 0
    for q, idx in groups.items():
        ii = np.array(idx)
        rr, rc = mrr_recall_at_5(s[ii], y[ii])
        per_q[q] = {"mrr@5": rr, "recall@5": rc}
        for a in ii[y[ii] == 1]:
            for b in ii[y[ii] == 0]:
                pair_n += 1; pair_ok += s[a] > s[b]
    p = _sigmoid(s)
    ll = float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
    return {"mean_mrr@5": float(np.mean([v["mrr@5"] for v in per_q.values()])),
            "mean_recall@5": float(np.mean([v["recall@5"] for v in per_q.values()])),
            "pairwise_accuracy": pair_ok / max(1, pair_n), "accuracy@0.5": float(((p > 0.5) == (y == 1)).mean()),
            "logloss": ll, "per_question": per_q}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
