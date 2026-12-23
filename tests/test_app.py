"""Headless UI test (Streamlit AppTest): every screen renders, and the Task 5 flows work through the real app."""
import os
import tempfile
from pathlib import Path

import pytest

from vaidh import config

st_testing = pytest.importorskip("streamlit.testing.v1")
pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")


@pytest.fixture()
def app(monkeypatch):
    import streamlit as st
    monkeypatch.setenv("VAIDH_DENSE", "lsa")
    monkeypatch.setattr(config, "STORE", Path(tempfile.mkdtemp()))
    st.cache_resource.clear()
    at = st_testing.AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception
    return at


def click(at, label_part):
    b = next(b for b in list(at.button) + list(at.sidebar.button) if label_part in b.label)
    b.click().run()
    return at


def goto(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def text_of(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [e.value for e in at.error] + [w.value for w in at.warning] + [s.value for s in at.success]
    parts += [str(df.value.to_dict()) for df in at.dataframe]
    return "\n".join(parts)


def test_all_screens_render_with_demo_data(app):
    click(app, "demo files")
    for p in ("Documents", "Library search", "Review", "Meetings", "Dependability"):
        goto(app, p)


def test_correction_flow_in_the_ui(app):
    click(app, "demo files")
    goto(app, "Review")
    assert "28 March 2026" in text_of(app)
    click(app, "Import corrected reply")
    goto(app, "Documents")
    assert any("CORRECTED_COPY" in s.value for s in app.success)
    next(r for r in app.radio if r.label.startswith("Use which copy")).set_value("v2").run()
    goto(app, "Review")
    t = text_of(app)
    assert "30 March 2026" in t and "28 March 2026" not in t.split("Open the evidence")[0]


def test_claim_c07_is_blocked_and_never_shows_other_clients_text(app):
    click(app, "demo files")
    goto(app, "Review")
    sel = next(s for s in app.selectbox if s.label == "Claim")
    sel.set_value(next(o for o in sel.options if o.startswith("C07"))).run()
    click(app, "Check this claim")
    t = text_of(app)
    assert "wrong_matter_evidence_must_not_be_returned" in t and "Malabar" not in t and "160,000" not in t


def test_switching_client_clears_screen_and_hides_other_clients_data(app):
    click(app, "demo files")
    goto(app, "Review")
    click(app, "Answer from this client")
    assert "matter-a-petition" in text_of(app) or "matter-a-response" in text_of(app)
    app.sidebar.selectbox[0].set_value(config.MATTER_B).run()
    t = text_of(app)
    assert "matter-a" not in t.split("Ask this client")[-1] and "Aster" not in t and "A-CEDAR-741" not in t     # previous answer gone
    click(app, "Answer from this client")
    t = text_of(app)
    assert "matter-b-private-note" in t and "Aster" not in t and "A-CEDAR-741" not in t and "Horizon" not in t
    goto(app, "Meetings")
    assert any("No meetings" in m.value for m in app.markdown)


def test_minutes_demo_and_model_unavailable_paths(app):
    click(app, "demo files")
    goto(app, "Meetings")
    click(app, "Generate minutes")                                   # default role source = model
    if (config.ARTIFACTS / "meeting" / "model").exists():
        assert not any("MODEL_UNAVAILABLE" in e.value for e in app.error)
        assert not any("Limited result" in w.value for w in app.warning)
    else:
        assert any("MODEL_UNAVAILABLE" in e.value for e in app.error)
        assert any("Limited result" in w.value for w in app.warning)
    next(r for r in app.radio if r.label == "Role source").set_value("gold_demo").run()
    click(app, "Generate minutes")
    assert any("DEMO ONLY" in m.value for m in app.markdown)


def test_failure_simulation_buttons(app):
    click(app, "demo files")
    goto(app, "Dependability")
    click(app, "damaged PDF")
    assert any("FILE_UNREADABLE" in e.value for e in app.error)


def test_search_and_cited_answer(app):
    goto(app, "Library search")
    click(app, "Search")
    assert any("results in" in m.value for m in app.markdown)
    click(app, "Write a cited answer")
    assert not app.exception
