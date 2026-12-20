"""Task 1 - split the 244-record legal library into passages WITHOUT touching the text.

Invariant (checked by verify_chunks): doc["text"][c.start:c.end] == c.text for every chunk, offsets are
zero-based code points, end-exclusive, and chunks never overlap or reorder.

Where we split (brainstorm Q2): at paragraph boundaries so a paragraph keeps its reasoning, then
greedily merge small neighbours up to ~TARGET words so short numbered paragraphs ('3. The appellant...')
are not orphaned from the sentence that explains them. Over-long paragraphs are cut at sentence ends.
Statutory extracts additionally split at clause starts ('(7)', 'Provided', 'Illustration') because
their PDF text has hard line wraps but no blank lines, and never cross a physical PDF page so each
chunk links to exactly one page.

Context is carried *beside* the text (title/court/year prefix for embedding, prev/next chunk ids),
never inside it, so offsets stay exact.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from . import config

TARGET_WORDS = 170
MAX_WORDS = 260
MIN_WORDS = 40

_BLANK = re.compile(r"\n[ \t]*\n+")
_CLAUSE = re.compile(r"\n(?=[ \t]*(?:\(\d+[A-Za-z]?\)|\([a-z]{1,3}\)|\d{1,3}[A-Z]?\.\s|Illustration|Explanation|Provided|Exception|Note\b))")
_SENT_END = re.compile(r"(?<=[.;:?!])\s+(?=[A-Z(\d])")


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    start: int
    end: int
    text: str
    word_count: int
    document_type: str
    court: str | None
    decision_date: str | None
    case_family_id: str
    title: str
    pdf_page: int | None  # statutes only: physical viewer page of the supplied original
    prev_id: str | None = None
    next_id: str | None = None

    def context_prefix(self) -> str:
        year = (self.decision_date or "")[:4]
        return " | ".join(x for x in (self.title, self.court or "", year) if x)

    def to_dict(self) -> dict:
        return asdict(self)


def _wc(s: str) -> int:
    return len(s.split())


def _units(text: str, lo: int, hi: int, statute: bool) -> list[tuple[int, int]]:
    """Paragraph-level units as (start, end) within text[lo:hi], whitespace trimmed, non-empty."""
    seg = text[lo:hi]
    cuts = [0]
    pat = _CLAUSE if statute else _BLANK
    for m in pat.finditer(seg):
        cuts.append(m.end() if not statute else m.start() + 1)
    cuts.append(len(seg))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        piece = seg[a:b]
        lead = len(piece) - len(piece.lstrip())
        trail = len(piece) - len(piece.rstrip())
        if piece.strip():
            out.append((lo + a + lead, lo + b - trail))
    return out


def _split_long(text: str, s: int, e: int) -> list[tuple[int, int]]:
    """Cut a paragraph longer than MAX_WORDS at sentence ends (then at word boundaries if needed)."""
    if _wc(text[s:e]) <= MAX_WORDS:
        return [(s, e)]
    seg = text[s:e]
    cuts = [0] + [m.end() for m in _SENT_END.finditer(seg)] + [len(seg)]
    pieces, cur_a = [], 0
    for c in cuts[1:]:
        if _wc(seg[cur_a:c]) >= TARGET_WORDS or c == len(seg):
            pieces.append((cur_a, c))
            cur_a = c
    out = []
    for a, b in pieces:
        if _wc(seg[a:b]) > MAX_WORDS:  # no sentence ends: hard-split at whitespace
            words = list(re.finditer(r"\S+", seg[a:b]))
            for i in range(0, len(words), TARGET_WORDS):
                chunk_words = words[i:i + TARGET_WORDS]
                out.append((a + chunk_words[0].start(), a + chunk_words[-1].end()))
        else:
            out.append((a, b))
    res = []
    for a, b in out:
        t = seg[a:b]
        res.append((s + a + (len(t) - len(t.lstrip())), s + b - (len(t) - len(t.rstrip()))))
    return [(a, b) for a, b in res if text[a:b].strip()]


def chunk_document(doc: dict) -> list[Chunk]:
    text = doc["text"]
    statute = doc["document_type"] == "statutory_extract"
    pm = doc.get("page_map") or []
    ranges = [(p["offset_start"], p["offset_end"], p["page"]) for p in pm] if (statute and pm) else [(0, len(text), None)]
    chunks: list[Chunk] = []
    for lo, hi, page in ranges:
        units: list[tuple[int, int]] = []
        for s, e in _units(text, lo, hi, statute):
            units.extend(_split_long(text, s, e))
        cur: list[tuple[int, int]] = []
        def flush():
            if cur:
                a, b = cur[0][0], cur[-1][1]
                chunks.append(Chunk(f"{doc['document_id']}:{a}-{b}", doc["document_id"], a, b, text[a:b],
                                    _wc(text[a:b]), doc["document_type"], doc.get("court"),
                                    doc.get("decision_date"), doc["case_family_id"], doc["title"], page))
                cur.clear()
        for u in units:
            words_cur = _wc(text[cur[0][0]:cur[-1][1]]) if cur else 0
            if cur and words_cur + _wc(text[u[0]:u[1]]) > MAX_WORDS or (cur and words_cur >= TARGET_WORDS):
                flush()
            cur.append(u)
        flush()
    # merge a tiny trailing chunk into its predecessor (same page) instead of leaving an orphan
    merged: list[Chunk] = []
    for c in chunks:
        if merged and c.word_count < MIN_WORDS and merged[-1].pdf_page == c.pdf_page \
                and merged[-1].word_count + c.word_count <= MAX_WORDS + MIN_WORDS:
            p = merged[-1]
            p.end, p.text = c.end, text[p.start:c.end]
            p.word_count, p.chunk_id = _wc(p.text), f"{p.document_id}:{p.start}-{c.end}"
        else:
            merged.append(c)
    for i, c in enumerate(merged):
        c.prev_id = merged[i - 1].chunk_id if i else None
        c.next_id = merged[i + 1].chunk_id if i + 1 < len(merged) else None
    return merged


def load_documents(path: Path | None = None) -> list[dict]:
    p = path or (config.DATA / "clean_corpus" / "documents.jsonl")
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build_chunks(docs: list[dict]) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d))
    return out


def verify_chunks(docs: list[dict], chunks: list[Chunk]) -> dict:
    """Hard checks used by the report and tests."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.document_id, []).append(c)
    errors, covered_words, total_words = [], 0, 0
    for d in docs:
        cs = by_doc.get(d["document_id"], [])
        if not cs:
            errors.append(f"{d['document_id']}: no chunks")
            continue
        prev_end = -1
        for c in cs:
            if d["text"][c.start:c.end] != c.text:
                errors.append(f"{c.chunk_id}: text != source slice")
            if c.start < prev_end:
                errors.append(f"{c.chunk_id}: overlaps previous chunk")
            prev_end = c.end
        covered = "\n".join(d["text"][c.start:c.end] for c in cs)  # separator only so word counting is not distorted
        lost = len(re.sub(r"\s+", "", d["text"])) - len(re.sub(r"\s+", "", covered))
        if lost:
            errors.append(f"{d['document_id']}: {lost} non-space chars not covered by any chunk")
        total_words += _wc(d["text"])
        covered_words += _wc(covered)
    wc = [c.word_count for c in chunks]
    return {"records": len(docs), "records_with_chunks": len(by_doc), "chunks": len(chunks),
            "source_words": total_words, "words_in_chunks": covered_words,
            "chunk_words_min": min(wc), "chunk_words_median": sorted(wc)[len(wc) // 2], "chunk_words_max": max(wc),
            "errors": errors[:20], "n_errors": len(errors)}
