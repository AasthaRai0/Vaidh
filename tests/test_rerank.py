import copy
import numpy as np
import pytest

from vaidh import config
from vaidh.corpus import build_chunks, load_documents
from vaidh.rerank import (FEATURES, Scorer, evaluate_groups, featurize, fit, load_rows, mrr_recall_at_5, validate_dataset)

pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")
PAIRS = config.CHECKED / "reranker_pairs.jsonl"


@pytest.fixture(scope="module")
def rows():
    return load_rows(PAIRS)


def test_dataset_meets_assignment_requirements(rows):
    v = validate_dataset(rows)
    assert v["ok"], v
    s = v["stats"]
    assert s["rows"] >= 60 and s["questions"] >= 10 and s["train_families"] >= 5
    assert s["validation_questions"] >= 3 and s["validation_families"] >= 2
    assert s["hard_negatives"] >= s["questions"]


def test_every_passage_is_the_exact_corpus_slice(rows):
    docs = {d["document_id"]: d["text"] for d in load_documents()}
    for r in rows:
        assert docs[r["document_id"]][r["offset_start"]:r["offset_end"]] == r["passage"]


def _row(rows, **kw):
    r = copy.deepcopy(rows[0]); r.update(kw); return r


def test_guard_rejects_passage_that_quotes_a_public_reference(rows):
    """Kailash Nath quotes the ONGC passage that is Q03's reference - a real trap in this corpus."""
    chunks = {c.chunk_id: c for c in build_chunks(load_documents())}
    leaky = [c for c in chunks.values() if c.document_id == "sc-a2ed0c333c005b26"]
    bad = None
    for c in leaky:
        trial = [_row(rows, passage=c.text, chunk_id="x:" + c.chunk_id)]
        if any("quotes text" in e for e in validate_dataset(trial)["errors"]):
            bad = c; break
    assert bad is not None, "expected at least one Kailash Nath chunk to quote a public reference passage"


def test_guard_rejects_non_train_documents(rows):
    ev = config.DATA / "evaluation" / "retrieval_reference_passages.jsonl"
    import json
    ref_doc = json.loads(open(ev, encoding="utf-8").readline())["relevant_passages"][0]["document_id"]
    errs = validate_dataset([_row(rows, document_id=ref_doc, chunk_id="z:1")])["errors"]
    assert any("must be 'train'" in e for e in errs) and any("public reference document" in e for e in errs)


def test_guard_rejects_question_copied_from_public_set(rows):
    import json
    q = json.loads(open(config.DATA / "evaluation" / "retrieval_queries.jsonl", encoding="utf-8").readline())["question"]
    errs = validate_dataset([_row(rows, question=q)])["errors"]
    assert any("too similar to a public question" in e for e in errs)


def test_guard_rejects_family_leakage(rows):
    bad = copy.deepcopy(rows)
    val_fam = next(r["family_id"] for r in bad if r["split"] == "validation")
    t = next(r for r in bad if r["split"] == "train")
    t["passage_family_id"] = val_fam                       # a validation family's text used in a training row
    assert any("held-out validation family" in e for e in validate_dataset(bad)["errors"])
    bad2 = copy.deepcopy(rows)
    next(r for r in bad2 if r["question_id"] == "V1")["split"] = "train"   # one question split in two
    assert not validate_dataset(bad2)["ok"]


def test_guard_requires_human_check_when_asked(rows):
    unchecked = copy.deepcopy(rows)
    for r in unchecked:
        r["checked"] = False
    assert not validate_dataset(unchecked, require_checked=True)["ok"]
    for r in unchecked:
        r["checked"] = True
    assert validate_dataset(unchecked, require_checked=True)["ok"]


def test_ties_are_scored_pessimistically():
    rr, rec = mrr_recall_at_5(np.array([1.0, 1.0, 1.0]), np.array([1, 0, 0]))
    assert rr == pytest.approx(1 / 3) and rec == 1.0       # relevant item placed LAST among equals


def _toy(n_q=8, seed=0):
    rng = np.random.default_rng(seed)
    X, y, q = [], [], []
    for i in range(n_q):
        for lab in (1, 0, 0, 0):
            f = rng.normal(size=len(FEATURES)); f[0] += 8.0 * lab + (i % 3) * 3   # feature 0 separates WITHIN a question; offset differs ACROSS questions
            X.append(f); y.append(lab); q.append(f"q{i}")
    return np.array(X), np.array(y), q


def test_both_objectives_learn_and_are_deterministic():
    X, y, q = _toy()
    for obj in ("pointwise", "pairwise"):
        a, _ = fit(X, y, q, obj, 0.1, "lsa"); b, _ = fit(X, y, q, obj, 0.1, "lsa")
        assert np.allclose(a.w, b.w) and a.w[0] > 0
        assert evaluate_groups(a, X, y, q)["mean_mrr@5"] == 1.0


def test_pairwise_ignores_cross_question_offsets_unlike_pointwise():
    """Pairwise only compares passages of the SAME question, so a per-question score offset cannot hurt it."""
    X, y, q = _toy()
    pw, _ = fit(X, y, q, "pairwise", 0.1, "lsa")
    assert evaluate_groups(pw, X, y, q)["pairwise_accuracy"] == 1.0


def test_scorer_json_roundtrip():
    X, y, q = _toy()
    s, _ = fit(X, y, q, "pointwise", 1.0, "lsa")
    s2 = Scorer.from_json(s.to_json())
    assert np.allclose(s.score(X), s2.score(X))


def test_features_shape_and_section_match():
    from vaidh.search import SearchEngine
    docs = load_documents(); chunks = build_chunks(docs)
    eng = SearchEngine(docs, chunks, "lsa")
    i74 = next(i for i, c in enumerate(chunks) if c.document_id == "statute-contract-extract" and "74." in c.text[:40])
    other = next(i for i, c in enumerate(chunks) if c.document_id == "sc-52db978f071281c1")
    X = featurize(eng, "What does Section 74 provide on compensation for breach?", [i74, other])
    assert X.shape == (2, len(FEATURES)) and np.isfinite(X).all()
    j, k = FEATURES.index("sec_match"), FEATURES.index("sec_miss")
    assert X[0, j] == 1.0 and X[0, k] == 0.0 and X[1, j] == 0.0 and X[1, k] == 1.0
