import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from vaidh import config
from vaidh.corpus import build_chunks, load_documents
from vaidh.fastpath import QueryVectorCache
from vaidh.registry import AccessDenied, cache_key
from vaidh.search import Filters, SearchEngine
from vaidh.workspace import ScopedCache, Workspace

pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")
A, B, PUB = config.MATTER_A, config.MATTER_B, config.SCOPE_PUBLIC
M = config.DATA / "matters"


@pytest.fixture()
def ws(tmp_path):
    w = Workspace(tmp_path / "ws")
    for f in ("petition", "response_v1"):
        w.import_file(M / "matter-a" / f"{f}.pdf", A)
    for f in ("private_note", "response"):
        w.import_file(M / "matter-b" / f"{f}.pdf", B)
    return w


# ------------------------------------------------------------------------------------------ scoped cache
def test_cache_entries_are_per_client_and_key_changes_with_bytes(tmp_path):
    c = ScopedCache(tmp_path)
    k = cache_key(A, "sha-of-file", "op", "p")
    c.put(A, k, {"x": 1}, {})
    assert c.get(A, k) == {"x": 1}
    assert c.get(B, k) is None                                         # other client, same key string
    assert cache_key(A, "sha-of-CORRECTED-file", "op", "p") != k       # new bytes -> new key
    assert cache_key(B, "sha-of-file", "op", "p") != k                 # other scope -> new key


def test_cache_refuses_a_mislabeled_entry(tmp_path):
    c = ScopedCache(tmp_path)
    c.put(A, "k1", {"secret": "A"}, {})
    (tmp_path / B).mkdir()
    (tmp_path / B / "k1.json").write_text((tmp_path / A / "k1.json").read_text())    # someone copies A's file into B's folder
    assert c.get(B, "k1") is None                                      # the entry says scope=A, so it is not served to B


# ------------------------------------------------------------------------------------------ workspace behaviour
def test_correction_flow_and_stale_cache(ws):
    c1 = ws.payment_comparison(A, "matter-a-petition", "matter-a-response")["value"]
    assert c1["reply"]["version"] == "v1" and c1["cache"] == "miss"
    assert ws.payment_comparison(A, "matter-a-petition", "matter-a-response")["value"]["cache"] == "hit"
    ws.import_file(M / "matter-a/response_v2.pdf", A)
    assert ws.payment_comparison(A, "matter-a-petition", "matter-a-response")["value"]["cache"] == "hit"   # nothing selected yet: still v1
    ws.select_reply(A, "matter-a-response", "v2")
    c2 = ws.payment_comparison(A, "matter-a-petition", "matter-a-response")["value"]
    assert c2["cache"] == "miss" and next(r for r in c2["rows"] if r["field"] == "payment_date")["reply"]["display"] == "30 March 2026"
    ws.select_reply(A, "matter-a-response", "v1")                                              # going back reuses the v1 entry
    assert ws.payment_comparison(A, "matter-a-petition", "matter-a-response")["value"]["cache"] == "hit"


def test_client_b_invoice_answer_has_no_client_a_text(ws):
    out = json.dumps(ws.ask_invoice(B, "INV-2026-017")["value"])
    for s in ("A-CEDAR-741", "Aster", "ASTER", "Horizon", "INR 80,000", "TXN-CEDAR-17"):
        assert s not in out
    assert "7 April 2026" in out
    # and A never sees B's private negotiation figure or note
    a = json.dumps(ws.ask_invoice(A, "INV-2026-017")["value"])
    assert "Malabar" not in a and "B-LOTUS-963" not in a and "210,000" not in a


def test_other_client_cannot_use_meeting_minutes_or_cache(ws):
    rows = [json.loads(l) for l in open(config.DATA / "meetings/public_eval.jsonl", encoding="utf-8")]
    row = next(r for r in rows if r["source_file"].endswith("client_a_meeting.txt"))
    mid = ws.register_meeting(A, row, config.PACK / row["source_file"])
    assert ws.minutes(A, mid, roles="gold_demo")["ok"]
    for res in (ws.minutes(A, mid, requester=B, roles="gold_demo"),
                ws.run("t", B, lambda t: ws.get_transcript(A, mid, B))):
        assert not res["ok"] and res["error"]["code"] == "ACCESS_DENIED"
    assert ws.meetings(B) == [] and ws.cache.keys(B) == []


def test_unreadable_file_is_a_structured_error_not_a_crash(ws, tmp_path):
    bad = tmp_path / "bad.pdf"; bad.write_bytes(b"not a pdf at all")
    r = ws.import_file(bad, A)
    assert not r["ok"] and r["error"]["code"] == "FILE_UNREADABLE" and r["error"]["extraction_step"] == "open_pdf"
    assert r["error"]["failed_step"] == "extract_and_register" and r["error"]["hint"]
    assert "Traceback" not in json.dumps(r)
    assert ws.import_file(M / "matter-a/response_v1.pdf", A)["ok"]                     # still usable afterwards


def test_model_unavailable_gives_limited_result_without_invented_roles(ws, tmp_path):
    rows = [json.loads(l) for l in open(config.DATA / "meetings/public_eval.jsonl", encoding="utf-8")]
    row = next(r for r in rows if r["source_file"].endswith("client_a_meeting.txt"))
    mid = ws.register_meeting(A, row, config.PACK / row["source_file"])
    r = ws.minutes(A, mid, roles="model", model_dir=tmp_path / "missing")
    assert not r["ok"] and r["error"]["code"] == "MODEL_UNAVAILABLE" and r["error"]["failed_step"] == "load_meeting_model"
    assert r["limited_result"]["turns"] > 0 and not any(k in r["limited_result"] for k in ("decisions", "actions", "roles"))


def test_diagnostics_rows_have_steps_but_no_document_text(ws, tmp_path):
    bad = tmp_path / "bad.pdf"; bad.write_bytes(b"x")
    ws.import_file(bad, A); ws.ask_invoice(A, "INV-2026-017")
    rows = ws.diag.tail(50)
    failed = next(r for r in rows if not r["ok"])
    assert failed["error"]["failed_step"] == "extract_and_register" and failed["steps"][0]["step"] == "hash_file"
    blob = json.dumps(rows)
    assert "Aster" not in blob and "480,000" not in blob


# ------------------------------------------------------------------------------------------ fastpath
@pytest.fixture(scope="module")
def eng():
    docs = load_documents()
    return SearchEngine(docs, build_chunks(docs), dense_backend="lsa")


Q = "Can a party recover compensation for breach of contract without proving actual loss?"


def test_fastpath_changes_nothing_but_speed(eng):
    f = Filters(court="Supreme Court of India")
    base = [eng.search(Q, m, k=20, filters=f)["full_ranking"] for m in ("sparse", "dense", "hybrid")]
    cache = QueryVectorCache(eng).enable()
    try:
        with cache.request(A):
            fast = [eng.search(Q, m, k=20, filters=f)["full_ranking"] for m in ("sparse", "dense", "hybrid")]
            fast2 = [eng.search(Q, m, k=20, filters=f)["full_ranking"] for m in ("sparse", "dense", "hybrid")]
    finally:
        cache.disable()
    assert base == fast == fast2 and cache.hits > 0


def test_fastpath_is_inactive_outside_a_request_and_isolated_by_client(eng):
    cache = QueryVectorCache(eng).enable()
    try:
        eng.search(Q, "hybrid", k=5)
        assert cache.stats()["entries"] == 0                           # nothing stored outside a request
        with cache.request(A):
            eng.search(Q, "hybrid", k=5)
        m = cache.misses
        with cache.request(B):
            eng.search(Q, "hybrid", k=5)
        assert cache.misses > m                                         # client B did not reuse A's vector
        assert cache.clear(A) > 0 and cache.stats()["entries"] > 0      # clearing A leaves B's entries alone
    finally:
        cache.disable()


def test_fastpath_vectors_are_read_only_and_disable_restores(eng):
    orig = eng.dense.scores
    cache = QueryVectorCache(eng, max_items=2).enable()
    with cache.request(A):
        v = eng.dense.scores(Q)
        with pytest.raises(ValueError):
            v[0] = 99.0
        for i in range(4):
            eng.dense.scores(Q + str(i))
    assert cache.stats()["entries"] <= 2                                # bounded LRU
    cache.disable()
    assert eng.dense.scores == orig


def test_diagnostics_shown_to_a_client_exclude_other_clients_rows(ws):
    ws.ask_invoice(A, "INV-2026-017"); ws.ask_invoice(B, "INV-2026-017")
    rows_b = ws.diag.tail(50, B)
    assert rows_b and all(r["scope"] in (B, PUB) for r in rows_b)
    assert "petition.pdf" not in json.dumps(rows_b) and "matter-a" not in json.dumps(rows_b)
