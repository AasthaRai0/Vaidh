"""Task 2 - turn retrieved passages into a SHORT, CITED answer (3-5 sentences) - without an LLM.

Why extractive: every sentence shown is copied verbatim from a retrieved passage (offsets recorded), so
nothing can be invented and every claim has a clickable source. The trade-off is that the answer is a
selection of the sources' own wording, not a fluent synthesis.

Honesty rules implemented here:
* `insufficient` when the top passages do not contain enough of the question's (idf-weighted) terms.
* A limiting / qualifying sentence is searched for explicitly (cue lexicon) and labelled - for a petition
  the cues look for material that cuts AGAINST the client's argument.
* Passages are historical text; nothing here certifies that a rule is still good law.
"""
from __future__ import annotations

import re

from .search import SearchEngine, content_terms

# ------------------------------------------------------------------------------------------ petition -> question
def derive_petition_question(petition_text: str) -> dict:
    """Deterministic: lift the researchable issue + the facts that colour it from the petition's own wording."""
    flat = re.sub(r"\s+", " ", petition_text)
    m = re.search(r"requests? research on whether (.+?)\.(?:\s|$)", flat, re.I)
    if not m:
        raise ValueError("petition has no 'requests research on whether ...' sentence; cannot derive a question")
    issue = re.sub(r"\b(prevent|bar|preclude|prohibit)s\b", r"\1", m.group(1))
    context = []
    d = re.search(r"was demanded (before [^.]+?)\.", flat)
    if d:
        context.append(f"demanded {d.group(1)}")
    if re.search(r"disputes that the certificate was voluntary", flat):
        context.append("disputed as not voluntary")
    question = f"Does {issue}?"
    search_query = question[:-1] + (f", where the certificate was {' and '.join(context)}?" if context else "?")
    return {"question": question, "search_query": search_query,
            "basis": {"issue_sentence": m.group(0).strip(), "context": context},
            "client_position": "the disputed no-dues certificate does not bar further payment claims or arbitration",
            # second query for material that LIMITS that position (generic settlement-doctrine vocabulary)
            "counter_query": question[:-1] + " voluntary free consent accord and satisfaction discharge binding no subsequent claim?"}


# ------------------------------------------------------------------------------------------ sentences
_ABBR = {"s", "ss", "no", "nos", "v", "vs", "dr", "mr", "mrs", "ors", "anr", "rs", "sec", "art", "cl", "para",
         "viz", "inc", "co", "ltd", "sri", "smt", "i.e", "e.g", "etc", "cf", "ibid", "pvt", "regd", "u", "w"}
_BOUND = re.compile(r"(?<=[.?!])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _BOUND.finditer(text):
        before = text[start:m.start() + 1]
        last = re.findall(r"[A-Za-z.]+", before)[-1].rstrip(".").lower() if re.findall(r"[A-Za-z.]+", before) else ""
        if last in _ABBR or (len(last) == 1 and last.isalpha()):
            continue
        spans.append((start, m.start() + 1 + len(re.match(r"[\"')\]]*", text[m.start() + 1:]).group())))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    out = []
    for a, b in spans:
        seg = text[a:b]
        a += len(seg) - len(seg.lstrip()); b -= len(seg) - len(seg.rstrip())
        if b > a:
            out.append((a, b))
    return out


GENERAL_CUES = re.compile(r"\b(however|but|unless|except|provided that|subject to|only if|not applicable|cannot|"
                          r"rare and exceptional|mere(?:ly)?|does not apply|not entitled)\b", re.I)
PETITION_LIMIT_CUES = re.compile(r"\b(binding|bound|free choice|voluntar\w*|accord and satisfaction|no subsequent claim|"
                                 r"cannot be any subsequent|estopped|waive[sd]?|final and conclusive|full and final)\b", re.I)


def _idf(engine: SearchEngine, term: str) -> float:
    j = engine.sparse.vocab.get(term)
    return float(engine.sparse.idf[j]) if j is not None else 0.0


def term_coverage(engine: SearchEngine, query: str, passages: list[str]) -> dict:
    """idf-weighted share of the question's content terms found in `passages`. A term that occurs NOWHERE in
    the library is weighted as maximally rare and counts as missing (so 'cryptocurrency' cannot be ignored)."""
    q = set(content_terms(query))
    max_idf = float(engine.sparse.idf.max())
    w = lambda t: _idf(engine, t) if t in engine.sparse.vocab else max_idf
    have = set()
    for p in passages:
        have |= set(content_terms(p))
    tot = sum(w(t) for t in q)
    got = sum(w(t) for t in q & have)
    absent = sorted(t for t in q if t not in engine.sparse.vocab)
    return {"coverage": (got / tot) if tot else 0.0, "query_terms": len(q),
            "missing_terms": sorted(q - have), "terms_absent_from_library": absent,
            "absent_weight_share": (len(absent) * max_idf / tot) if tot else 0.0}


def build_answer(engine: SearchEngine, query: str, hits: list[dict], petition: bool = False,
                 n_sentences: int = 4, min_coverage: float = 0.45, max_absent_share: float = 0.15, use_top: int = 6,
                 counter_hits: list[dict] | None = None, counter_query: str | None = None) -> dict:
    """hits = [SearchEngine.describe(h), ...] in ranked order.
    counter_hits/counter_query: results of a SECOND search aimed at material that limits the client's
    position (petition flow); the 'limiting' sentence is then taken from there."""
    top = hits[:use_top]
    cov = term_coverage(engine, query, [h["text"] for h in top[:3]])
    if not top or cov["coverage"] < min_coverage or cov["absent_weight_share"] > max_absent_share:
        why = (f"key terms appear nowhere in the library: {', '.join(cov['terms_absent_from_library'])}"
               if cov["absent_weight_share"] > max_absent_share else
               f"the top passages cover only {cov['coverage']:.0%} (idf-weighted) of the question's terms "
               f"(missing: {', '.join(cov['missing_terms'][:8]) or 'n/a'})")
        return {"status": "insufficient", "coverage": cov,
                "message": f"The supplied library cannot answer this reliably: {why}. "
                           "Rephrase, relax filters, or look at other sources. (Heuristic: it detects missing vocabulary, "
                           "not every kind of irrelevance.)",
                "sentences": [], "citations": []}
    q_terms = {t for t in content_terms(query) if t in engine.sparse.vocab}
    denom = sum(_idf(engine, t) for t in q_terms) or 1.0
    cands = []
    for pi, h in enumerate(top):
        for a, b in split_sentences(h["text"]):
            s = h["text"][a:b]
            nw = len(s.split())
            if nw < 7 or nw > 80:
                continue
            terms = set(content_terms(s))
            sc = sum(_idf(engine, t) for t in terms & q_terms) / denom + 0.12 / (pi + 1)
            cands.append({"text": s, "score": sc, "p": pi, "start": h["start"] + a, "end": h["start"] + b, "terms": terms})
    cands.sort(key=lambda c: -c["score"])
    chosen, per_p = [], {}
    for c in cands:
        if len(chosen) >= n_sentences or c["score"] < 0.18:
            break
        if per_p.get(c["p"], 0) >= 2 or any(len(c["terms"] & x["terms"]) / max(1, len(c["terms"] | x["terms"])) > 0.6 for x in chosen):
            continue
        chosen.append(c); per_p[c["p"]] = per_p.get(c["p"], 0) + 1
    cues = PETITION_LIMIT_CUES if petition else GENERAL_CUES
    limiting = None
    pool_hits = top
    if counter_hits:  # re-score sentences of the counter-evidence search against the counter query
        pool_hits = counter_hits[:use_top]
        cq = {t for t in content_terms(counter_query or query) if t in engine.sparse.vocab}
        cd = sum(_idf(engine, t) for t in cq) or 1.0
        cands = []
        for pi, h in enumerate(pool_hits):
            for a, b in split_sentences(h["text"]):
                sx = h["text"][a:b]
                if 7 <= len(sx.split()) <= 80:
                    sc = sum(_idf(engine, t) for t in set(content_terms(sx)) & cq) / cd + 0.12 / (pi + 1)
                    cands.append({"text": sx, "score": sc, "p": pi, "start": h["start"] + a, "end": h["start"] + b})
        cands.sort(key=lambda c: -c["score"])
    for c in cands:  # best-scoring sentence with a limiting cue that is not already chosen
        if cues.search(c["text"]) and c["score"] >= 0.10 and not any(
                c["start"] == x["start"] and pool_hits is top and c["p"] == x["p"] for x in chosen):
            limiting = c; break
    if limiting is not None and len(chosen) >= n_sentences + 1:
        chosen = chosen[:n_sentences]
    sel = [(c, "supporting") for c in chosen] + ([(limiting, "limiting")] if limiting else [])
    sel.sort(key=lambda t: (t[1] == "limiting", t[0]["p"], t[0]["start"]))
    cites, out = {}, []
    for c, label in sel:
        src = pool_hits if (label == "limiting" and counter_hits) else top
        h = src[c["p"]]
        n = cites.setdefault((id(src), c["p"]), len(cites) + 1)
        c["_h"] = h
        out.append({"text": c["text"], "label": label, "cite": n, "document_id": h["document_id"],
                    "start": c["start"], "end": c["end"], "via_graph": h["via_graph"]})
    seen_h = {}
    for c, _l in sel:
        seen_h[cites[(id(pool_hits if (_l == "limiting" and counter_hits) else top), c["p"])]] = c["_h"]
    citations = [{"cite": n, **{k: h[k] for k in ("document_id", "title", "court", "decision_date", "chunk_id",
                                                  "start", "end", "source", "via_graph")}} for n, h in sorted(seen_h.items())]
    return {"status": "answered", "coverage": cov, "sentences": out, "citations": citations,
            "limiting_found": limiting is not None,
            "note": ("No limiting/qualifying sentence found in the top passages." if limiting is None else
                     "One sentence is labelled 'limiting' by a cue-word heuristic - read it in context before relying on it."),
            "disclaimer": "Historical passages from the supplied library; no check that the rule is current law."}


def format_answer(ans: dict) -> str:
    if ans["status"] != "answered":
        return ans["message"]
    lines = [f"{s['text']} [{s['cite']}]" + ("  <- limiting evidence" if s["label"] == "limiting" else "") for s in ans["sentences"]]
    refs = [f"[{c['cite']}] {c['title']} ({c['decision_date'] or 'n.d.'}), {c['document_id']} chars {c['start']}-{c['end']}"
            for c in ans["citations"]]
    return "\n".join(lines) + "\n\n" + "\n".join(refs)
