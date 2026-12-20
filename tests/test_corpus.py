import pytest
from vaidh import config
from vaidh.corpus import load_documents, build_chunks, verify_chunks

pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")


def test_all_records_and_words_covered_with_exact_offsets():
    docs = load_documents()
    r = verify_chunks(docs, build_chunks(docs))
    assert r["records"] == r["records_with_chunks"] == 244
    assert r["source_words"] == r["words_in_chunks"] == 1_000_000
    assert r["n_errors"] == 0, r["errors"]


def test_statute_chunks_stay_on_one_page():
    docs = [d for d in load_documents() if d["document_type"] == "statutory_extract"]
    for c in build_chunks(docs):
        assert c.pdf_page is not None
