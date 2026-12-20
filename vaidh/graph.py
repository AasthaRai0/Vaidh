"""Task 2 Part 2 - a small knowledge graph that connects judgments to the statute section they apply.

Scope (deliberately small, 10-15 records): only the Indian Contract Act extract + the judgments that
mention its sections. Full-library search still uses all 244 records; the graph only ADDS candidates.

Nodes   law:contract-act:<N>   a section of the Indian Contract Act, 1872 (exists only if the supplied
                               extract has that section's heading, so it can be opened in the PDF)
        chunk:<chunk_id>       a passage
Edges   chunk --mentions--> law:...        evidence = the sentence in the judgment naming the section
        law:... --defined_in--> chunk      evidence = the section heading text in the statute extract
Every edge stores (document_id, start, end, exact_text) and is verified against the source text at build time.

Entity resolution (the hard part): "Section 74" alone is ambiguous - many Acts have a s.74.
  explicit               'Contract Act' within +-150 chars of the mention
  inferred_from_document no other Act named nearby AND the same judgment names the Contract Act elsewhere
  skipped                another Act/Code named nearby (Evidence Act, Arbitration Act, ...) or nothing ties it to
                         the Contract Act. Skipped mentions are kept in `skipped` for transparency.
Graph passages obey the SAME filter mask as normal search: a link can never bypass court/date/type filters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .answer import split_sentences
from .search import SearchEngine

ACT_KEY, ACT_NAME = "contract-act", "Indian Contract Act, 1872"
_SEC = re.compile(r"\b(?:[Ss]ections?|[Ss]ec\.|[Ss]s?\.)\s*((?:\d{1,3}[A-Z]?(?:\(\w+\))*(?:\s*(?:,|and|&|or)\s*(?=\d))?)+)")
_NUM = re.compile(r"\d{1,3}[A-Z]?")
_OTHER_ACT = re.compile(r"\b(Evidence|Arbitration(?: and Conciliation)?|Limitation|Sale of Goods|Specific Relief|Companies|"
                        r"Penal|Income[- ]?tax|Transfer of Property|Civil Procedure|Criminal Procedure|Negotiable Instruments|"
                        r"Constitution|Railways?|Partnership|Registration|Stamp)\b[^.]{0,25}\b(Act|Code)\b", re.I)
_HEADING = re.compile(r"(?m)^[ \t]*(\d{1,3}[A-Z]?)\.[ \t]*([A-Z][^\n—]{3,140}(?:\n[^\n—]{0,110})?)—")


@dataclass
class Edge:
    kind: str            # mentions | defined_in
    src: str
    dst: str
    confidence: str      # explicit | inferred_from_document | heading
    document_id: str
    start: int
    end: int
    text: str
    chunk_idx: int


class LawGraph:
    def __init__(self, engine: SearchEngine, record_ids: list[str], statute_id: str = "statute-contract-extract"):
        self.engine, self.record_ids, self.statute_id = engine, list(record_ids), statute_id
        self.sections: dict[str, dict] = {}      # "74" -> {"heading": ..., "chunk_idx": ...}
        self.edges: list[Edge] = []
        self.skipped: list[dict] = []
        self._by_section_mentions: dict[str, list[Edge]] = {}
        self._chunks_of = {}
        for i, c in enumerate(engine.chunks):
            self._chunks_of.setdefault(c.document_id, []).append(i)
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self):
        eng = self.engine
        st = eng.docs[self.statute_id]
        for m in _HEADING.finditer(st["text"]):
            sec = m.group(1)
            ci = next((i for i in self._chunks_of[self.statute_id]
                       if eng.chunks[i].start <= m.start() < eng.chunks[i].end), None)
            if ci is None or sec in self.sections:
                continue
            txt = st["text"][m.start():m.end()]
            self.sections[sec] = {"heading": re.sub(r"\s+", " ", txt).strip(), "chunk_idx": ci}
            self.edges.append(Edge("defined_in", f"law:{ACT_KEY}:{sec}", f"chunk:{eng.chunks[ci].chunk_id}", "heading",
                                   self.statute_id, m.start(), m.end(), txt, ci))
        for did in self.record_ids:
            if did == self.statute_id:
                continue
            doc = eng.docs[did]; text = doc["text"]
            names_contract_act = "Contract Act" in text
            for ci in self._chunks_of[did]:
                c = eng.chunks[ci]
                for m in _SEC.finditer(c.text):
                    win = c.text[max(0, m.start() - 150): m.end() + 150]
                    absolute = c.start + m.start()
                    if _OTHER_ACT.search(win) and "Contract Act" not in win:
                        conf = None; why = "another Act/Code named nearby"
                    elif "Contract Act" in win:
                        conf, why = "explicit", ""
                    elif names_contract_act:
                        conf, why = "inferred_from_document", ""
                    else:
                        conf, why = None, "no tie to the Contract Act"
                    for num in _NUM.findall(m.group(1)):
                        if num not in self.sections:
                            continue  # not a section we hold the text of
                        if conf is None:
                            self.skipped.append({"document_id": did, "section": num, "reason": why,
                                                 "context": re.sub(r"\s+", " ", win)[:200]})
                            continue
                        sents = split_sentences(c.text)
                        a, b = next(((x, y) for x, y in sents if x <= m.start() < y), (m.start(), m.end()))
                        b = min(b, a + 500)
                        e = Edge("mentions", f"chunk:{c.chunk_id}", f"law:{ACT_KEY}:{num}", conf, did,
                                 c.start + a, c.start + b, c.text[a:b], ci)
                        self.edges.append(e)
                        self._by_section_mentions.setdefault(num, []).append(e)
        # verification: every edge's text must equal the source slice
        for e in self.edges:
            assert eng.docs[e.document_id]["text"][e.start:e.end] == e.text, e

    # ------------------------------------------------------------------ introspection / export
    def summary(self) -> dict:
        docs = {e.document_id for e in self.edges}
        return {"act": ACT_NAME, "records_requested": len(self.record_ids), "records_with_edges": len(docs),
                "section_nodes": {k: v["heading"] for k, v in self.sections.items() if any(
                    e.dst.endswith(f":{k}") for e in self.edges if e.kind == "mentions")},
                "edges": len(self.edges), "mention_edges": sum(e.kind == "mentions" for e in self.edges),
                "by_confidence": {k: sum(e.confidence == k for e in self.edges) for k in ("explicit", "inferred_from_document", "heading")},
                "skipped_mentions": len(self.skipped)}

    def to_json(self) -> dict:
        return {"record_ids": self.record_ids, "summary": self.summary(), "edges": [e.__dict__ for e in self.edges],
                "skipped": self.skipped[:50]}

    def sections_in(self, text: str) -> list[tuple[str, bool]]:
        """(section number, act_named_explicitly) mentioned in free text (a question)."""
        out = []
        for m in _SEC.finditer(text):
            for n in _NUM.findall(m.group(1)):
                out.append((n, "Contract Act" in text))
        return out


class GraphRetriever:
    """Adds passages reachable through law-section nodes from (a) the question, (b) the top seed passages."""

    def __init__(self, graph: LawGraph, per_node: int = 3, max_total: int = 4):
        self.g, self.per_node, self.max_total = graph, per_node, max_total

    def expand(self, query: str, seeds: list[int], mask: np.ndarray, rel: np.ndarray | None = None):
        """rel[i] = query relevance of passage i (fused Sparse+Dense rank score over ALL allowed passages).
        Graph candidates are ordered by (class, relevance), so the graph widens the pool but never ranks a passage
        highly merely because it names the section."""
        g, eng = self.g, self.g.engine
        info = {"nodes_used": {}, "notes": [], "blocked_by_filter": []}
        nodes: dict[str, dict] = {}
        seed_set = set(seeds)
        for e in g.edges:
            if e.kind == "mentions" and e.chunk_idx in seed_set:
                n = e.dst.rsplit(":", 1)[1]
                nodes.setdefault(n, {"support": 0, "via": []})
                nodes[n]["support"] += 1; nodes[n]["via"].append(e)
        for n, explicit in g.sections_in(query):
            if n in g.sections:
                if explicit or n in nodes:
                    nodes.setdefault(n, {"support": 0, "via": []})["support"] += 1
                else:
                    info["notes"].append(f"'Section {n}' in the question is ambiguous (no Act named and no seed passage "
                                         f"ties it to the Contract Act) - not expanded.")
        cand: dict[int, tuple[float, list]] = {}
        R = (lambda i: float(rel[i])) if rel is not None else (lambda i: 0.0)
        for n, d in nodes.items():
            law = f"law:{ACT_KEY}:{n}"
            info["nodes_used"][n] = {"heading": g.sections[n]["heading"], "seed_support": d["support"]}
            step_in = ([{"from": d["via"][0].src, "edge": "mentions", "to": law, "confidence": d["via"][0].confidence,
                         "document_id": d["via"][0].document_id, "start": d["via"][0].start, "end": d["via"][0].end,
                         "evidence": d["via"][0].text}] if d["via"] else
                       [{"from": "question", "edge": "names", "to": law, "evidence": query}])
            # (1) statute passage that defines the section
            sci = g.sections[n]["chunk_idx"]
            defn = next(e for e in g.edges if e.kind == "defined_in" and e.dst == f"chunk:{eng.chunks[sci].chunk_id}"
                        and e.src == law)
            if mask[sci]:
                cand[sci] = ((10.0, R(sci)), step_in + [{"from": law, "edge": "defined_in", "to": defn.dst,
                                                              "confidence": "heading", "document_id": defn.document_id,
                                                              "start": defn.start, "end": defn.end, "evidence": defn.text}])
            else:
                info["blocked_by_filter"].append({"chunk": eng.chunks[sci].chunk_id, "document_id": defn.document_id,
                                                  "reason": "filtered out (court/date/type); graph may not bypass filters"})
            # (2) other passages that mention the section (explicit mentions first)
            ments = sorted([e for e in g._by_section_mentions.get(n, []) if e.chunk_idx not in seed_set],
                           key=lambda e: (-R(e.chunk_idx), e.chunk_idx))
            added = 0
            for e in ments:
                if added >= self.per_node:
                    break
                if not mask[e.chunk_idx]:
                    info["blocked_by_filter"].append({"chunk": eng.chunks[e.chunk_idx].chunk_id, "document_id": e.document_id,
                                                      "reason": "filtered out (court/date/type)"})
                    continue
                if e.chunk_idx in cand:
                    continue
                cand[e.chunk_idx] = ((5.0, R(e.chunk_idx)),
                                     step_in + [{"from": law, "edge": "mentioned_in", "to": e.src, "confidence": e.confidence,
                                                 "document_id": e.document_id, "start": e.start, "end": e.end, "evidence": e.text}])
                added += 1
        ranked = sorted(cand.items(), key=lambda kv: (-kv[1][0][0], -kv[1][0][1], kv[0]))[: self.max_total]
        g_list = [i for i, _ in ranked]
        return g_list, {i: v for i, v in ranked}, info
