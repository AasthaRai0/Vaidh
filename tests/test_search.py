"""Task 2 tests. Use the offline LSA dense backend so they run without downloading a model."""
import numpy as np
import pytest

from vaidh import config
from vaidh.corpus import Chunk, build_chunks, load_documents
from vaidh.search import Filters, SearchEngine, load_eval, matches_reference, rrf, score_ranking, tokenize
from vaidh.answer import build_answer, derive_petition_question, split_sentences
from vaidh.graph import GraphRetriever, LawGraph
from vaidh.pdfio import extract_page

pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")


@pytest.fixture(scope="module")
def eng():
    docs = load_documents()
    return SearchEngine(docs, build_chunks(docs), dense_backend="lsa")


@pytest.fixture(scope="module")
def evalset():
    qs, refs = load_eval()
    return {q["query_id"]: q for q in qs}, refs


def test_all_records_and_words_indexed(eng):
    c = eng.coverage()
    assert c["sparse"]["records"] == c["dense"]["records"] == 244
    assert c["sparse"]["words"] == c["dense"]["words"] == 1_000_000


def test_tokenizer_keeps_numbers_and_negations():
    t = tokenize("Section 74 does NOT apply")
    assert "74" in t and "not" in t


def test_rrf_is_rank_based_and_deterministic():
    fused = rrf({"a": [1, 2, 3], "b": [3, 1, 9]})
    assert [i for i, _ in fused][:2] == [1, 3] or [i for i, _ in fused][:2] == [3, 1]
    assert fused == rrf({"a": [1, 2, 3], "b": [3, 1, 9]})


def test_filters_are_never_bypassed_by_any_method(eng, evalset):
    Q, _ = evalset
    q = Q["Q01"]; f = Filters.from_query(q)
    for m in ("sparse", "dense", "hybrid"):
        for h in eng.search(q["question"], m, k=20, filters=f)["hits"]:
            c = eng.chunks[h.idx]
            assert c.court == "Supreme Court of India" and c.decision_date <= "2005-12-31"


def test_missing_metadata_policy(eng, evalset):
    Q, _ = evalset
    # court filter set -> statutes (court null) excluded; no filter -> statute reachable
    r1 = eng.search("Section 74 compensation penalty", "hybrid", k=20, filters=Filters(court="Supreme Court of India"))
    assert all(eng.chunks[h.idx].document_type == "judgment" for h in r1["hits"])
    assert "statute-contract-extract" in r1["filter_report"]["excluded_docs_missing_metadata"]
    q9 = Q["Q09"]; r9 = eng.search(q9["question"], "hybrid", k=5, filters=Filters.from_query(q9))
    assert eng.chunks[r9["hits"][0].idx].document_id == "statute-contract-extract"


def test_matching_rule_needs_real_overlap():
    doc = {"text_sha256": "x"}
    ref = {"document_id": "d", "text_sha256": "x", "offset_start": 1000, "offset_end": 2000}
    mk = lambda a, b, d="d": Chunk("c", d, a, b, "", 0, "judgment", None, None, "f", "t", None)
    assert matches_reference(mk(900, 1900), doc, ref)            # 90% of reference
    assert not matches_reference(mk(1900, 2900), doc, ref)       # 10% -> no
    assert not matches_reference(mk(1000, 2000, "other"), doc, ref)
    assert not matches_reference(mk(1000, 2000), {"text_sha256": "different version"}, ref)
    assert matches_reference(mk(1400, 1600), doc, ref)           # chunk inside the reference counts


def test_q03_q05_q08_q09_found_by_sparse(eng, evalset):
    Q, R = evalset
    for qid in ("Q03", "Q05", "Q08", "Q09"):
        q = Q[qid]; res = eng.search(q["question"], "sparse", k=10, filters=Filters.from_query(q))
        assert score_ranking(eng, res["full_ranking"], R[qid])["recall@5"] == 1.0, qid


def test_answer_sentences_are_verbatim_and_cited(eng, evalset):
    Q, _ = evalset; q = Q["Q05"]
    hits = [eng.describe(h) for h in eng.search(q["question"], "hybrid", k=6, filters=Filters.from_query(q))["hits"]]
    a = build_answer(eng, q["question"], hits)
    assert a["status"] == "answered" and 3 <= len(a["sentences"]) <= 5 + 1
    for s in a["sentences"]:
        doc = eng.docs[s["document_id"]]["text"]
        assert doc[s["start"]:s["end"]] == s["text"]            # exact source slice
        assert any(c["cite"] == s["cite"] for c in a["citations"])


def test_out_of_scope_question_is_refused(eng):
    q = "What is the capital gains tax rate on cryptocurrency mining income?"
    hits = [eng.describe(h) for h in eng.search(q, "hybrid", k=6, filters=Filters(court="Supreme Court of India"))["hits"]]
    assert build_answer(eng, q, hits)["status"] == "insufficient"


def test_sentence_splitter_keeps_section_abbreviations():
    s = "Compensation is fixed by s. 74 of the Act. The court may reduce it."
    parts = [s[a:b] for a, b in split_sentences(s)]
    assert len(parts) == 2 and parts[0].endswith("Act.")


def test_petition_question_is_derived_from_the_petition_text():
    txt = extract_page(str(config.DATA / "matters/matter-a/petition.pdf"), 1, "en", "auto").text
    d = derive_petition_question(txt)
    assert "no-dues certificate" in d["question"] and "arbitration" in d["question"]
    with pytest.raises(ValueError):
        derive_petition_question("No research request in here.")


@pytest.fixture(scope="module")
def graph(eng):
    ids = ["sc-796c056cd27c4167", "sc-2438a5933b0f5db1", "sc-26aa2adfaf277f30", "sc-7e4e483983b04ca5", "statute-contract-extract"]
    return LawGraph(eng, ids)


def test_graph_edges_match_source_text(eng, graph):
    assert graph.edges
    for e in graph.edges:
        assert eng.docs[e.document_id]["text"][e.start:e.end] == e.text


def test_graph_cannot_bypass_filters(eng, graph, evalset):
    Q, _ = evalset
    gr = GraphRetriever(graph)
    q = Q["Q01"]; f = Filters.from_query(q)
    r = eng.search(q["question"], "hybrid", k=10, filters=f, graph=gr)
    assert all(eng.chunks[h.idx].court == "Supreme Court of India" for h in r["hits"])
    assert r["graph_info"]["blocked_by_filter"]            # the statute passage was reachable but blocked


def test_graph_adds_statute_for_unfiltered_question(eng, graph, evalset):
    Q, _ = evalset
    q = Q["Q09"]
    r = eng.search(q["question"], "hybrid", k=5, filters=Filters.from_query(q), graph=GraphRetriever(graph))
    g = [h for h in r["hits"] if h.via_graph]
    assert g and eng.chunks[g[0].idx].document_id == "statute-contract-extract" and g[0].path[-1]["edge"] == "defined_in"


def test_graph_keeps_base_top3(eng, graph, evalset):
    Q, _ = evalset; q = Q["Q03"]; f = Filters.from_query(q)
    off = eng.search(q["question"], "hybrid", k=5, filters=f)["hits"]
    on = eng.search(q["question"], "hybrid", k=5, filters=f, graph=GraphRetriever(graph))["hits"]
    assert [h.idx for h in off[:3]] == [h.idx for h in on[:3]]
