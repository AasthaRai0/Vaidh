import os, pytest
from pathlib import Path
from vaidh import config
from vaidh.registry import Registry, SourceRef, AccessDenied

pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")
A, B, PUB = config.MATTER_A, config.MATTER_B, config.SCOPE_PUBLIC
M = config.DATA / "matters"


@pytest.fixture()
def reg(tmp_path):
    r = Registry(tmp_path / "store")
    r.ingest(M / "matter-a/petition.pdf", A)
    r.ingest(M / "matter-a/response_v1.pdf", A)
    return r


def test_corrected_copy_keeps_original_and_flags_newer(reg):
    res = reg.ingest(M / "matter-a/response_v2.pdf", A)
    assert res.decision == "CORRECTED_COPY" and res.version_id == "v2" and res.document_id == "matter-a-response"
    assert any("28 March" in l for l in res.diff) and any("30 March" in l for l in res.diff)
    v1 = reg.get_version(A, "matter-a-response", "v1", A)
    pt = reg.page(v1, 1)
    start = pt.text.index("INR 480,000 was paid on")
    ref = reg.make_ref(v1, 1, start, start + 60)
    assert reg.current_version(A, "matter-a-response") == "v1"      # starts with the original
    reg.select_current(A, "matter-a-response", "v2", A)
    old = reg.open_source(ref.uri(), A)                              # old link after selecting v2
    assert "28 March 2026" in old["quote"] and old["newer_versions"] == ["v2"] and "newer copy" in old["notice"]
    assert reg.current_version(A, "matter-a-response") == "v2"


def test_petition_is_a_different_document_not_a_correction(reg):
    docs = {d["document_id"] for d in reg.list_documents(A)}
    assert docs == {"matter-a-petition", "matter-a-response"}


def test_identical_upload_under_other_filename(reg, tmp_path):
    copy = tmp_path / "totally_different_name.pdf"
    copy.write_bytes((M / "matter-a/response_v1.pdf").read_bytes())
    res = reg.ingest(copy, A)
    assert res.decision == "IDENTICAL_UPLOAD" and res.version_id == "v1"
    assert len([v for v in reg.versions(A, "matter-a-response")]) == 1


def test_hindi_duplicate_public():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        r = Registry(Path(t))
        raw = config.DATA / "raw_pdfs"
        r.ingest(raw / "statute_contract_source_hi.pdf", PUB, pages=[2], lang="hi", mode="native")
        res = r.ingest(raw / "statute_contract_source_hi_duplicate.pdf", PUB, pages=[2], lang="hi", mode="native")
        assert res.decision == "IDENTICAL_UPLOAD"


def test_client_isolation(reg):
    reg.ingest(M / "matter-b/response.pdf", B)
    reg.ingest(M / "matter-b/private_note.pdf", B)
    # B only sees B (+public); never A
    seen = {(d["scope"], d["document_id"]) for d in reg.list_documents(B)}
    assert all(s in (B, PUB) for s, _ in seen) and not any("matter-a" in d for _, d in seen)
    # B cannot open an A link, and the error does not confirm existence
    v1 = reg.get_version(A, "matter-a-response", "v1", A)
    ref = reg.make_ref(v1, 1, 0, 10)
    with pytest.raises(AccessDenied) as e:
        reg.open_source(ref.uri(), B)
    assert "A-CEDAR" not in str(e.value) and "matter-a" not in str(e.value)


def test_same_bytes_in_other_scope_never_dedupes_across_clients(reg):
    res = reg.ingest(M / "matter-a/response_v1.pdf", B)   # same bytes, other client
    assert res.decision == "NEW_DOCUMENT" and res.scope == B


def test_unreadable_file_reports_step(tmp_path):
    from vaidh.pdfio import ExtractionError
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(ExtractionError) as e:
        Registry(tmp_path / "s").ingest(bad, A)
    assert e.value.step == "open_pdf"
