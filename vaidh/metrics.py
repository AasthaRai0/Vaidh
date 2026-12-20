"""Small, dependency-free metric helpers (CER, entity P/R/F1, Recall@k, MRR@k)."""
import re
import unicodedata
from collections import Counter


def normalise_for_cer(s: str) -> str:
    """NFKC + collapse all whitespace. Applied identically to prediction and reference."""
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, ref: str, normalise: bool = True) -> dict:
    if normalise:
        pred, ref = normalise_for_cer(pred), normalise_for_cer(ref)
    d = levenshtein(pred, ref)
    return {"cer": d / max(1, len(ref)), "edits": d, "ref_chars": len(ref), "normalised": normalise}


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0  # 0 when undefined
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def entity_prf(pred: list[tuple], gold: list[tuple]) -> dict:
    """Multiset match on (span_text, label). Each gold entity is counted once."""
    pc, gc = Counter(pred), Counter(gold)
    tp = sum((pc & gc).values())
    out = prf(tp, sum(pc.values()) - tp, sum(gc.values()) - tp)
    out["missed"] = list((gc - pc).elements())
    out["extra"] = list((pc - gc).elements())
    return out


def recall_at_k(ranked_hits: list[bool], n_refs: int, k: int = 5) -> float:
    """ranked_hits[i] = id of the reference matched by result i (or None). Each ref counts once."""
    found = {h for h in ranked_hits[:k] if h is not None}
    return len(found) / n_refs if n_refs else 0.0


def mrr_at_k(ranked_hits: list, k: int = 5) -> float:
    for i, h in enumerate(ranked_hits[:k], 1):
        if h is not None:
            return 1.0 / i
    return 0.0
