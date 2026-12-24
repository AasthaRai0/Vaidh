"""Vaidh - local legal workspace (Streamlit).

    streamlit run app.py
Environment: VAIDH_PACK=/path/to/Applied_AI_Student_Pack   VAIDH_DENSE=st|lsa (default st; falls back to lsa loudly)
"""
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st

from vaidh import config
from vaidh.answer import build_answer
from vaidh.claims import ClaimChecker, score_claims
from vaidh.corpus import build_chunks, load_documents
from vaidh.fastpath import QueryVectorCache
from vaidh.meeting_data import load_split
from vaidh.minutes import render_markdown
from vaidh.ner import extract_entities
from vaidh.pdfio import render_page_png, span_boxes
from vaidh.search import Filters, SearchEngine
from vaidh.sysinfo import hardware, peak_rss_mib, rss_mib, summarize_ms
from vaidh.workspace import Workspace

MATTER_A, MATTER_B, PUBLIC = config.MATTER_A, config.MATTER_B, config.SCOPE_PUBLIC
FOLDERS = {MATTER_A: "Client A (matter-a)", MATTER_B: "Client B (matter-b)"}
st.set_page_config(page_title="Vaidh", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      [data-testid="stSidebar"] { min-width: 250px; }
      .stDataFrame { border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing 244 records (first run downloads embeddings)...")
def get_engine():
    docs = load_documents()
    chunks = build_chunks(docs)
    want = os.environ.get("VAIDH_DENSE", "st")
    note = ""
    try:
        eng = SearchEngine(docs, chunks, want)
    except Exception as e:  # noqa: BLE001
        if want != "st":
            raise
        note = f"Dense fallback active ({type(e).__name__}: TF-IDF+SVD, not embeddings)."
        eng = SearchEngine(docs, chunks, "lsa")
    return eng, note, {d["document_id"]: d for d in docs}


@st.cache_resource
def get_workspace():
    return Workspace(config.STORE / "workspace")


@st.cache_resource
def get_fastpath():
    eng, _, _ = get_engine()
    return QueryVectorCache(eng).enable()


@st.cache_resource
def get_graph():
    from vaidh.graph import GraphRetriever, LawGraph

    eng, _, _ = get_engine()
    gj = config.ARTIFACTS / "task2" / "graph.json"
    ids = (
        json.loads(gj.read_text(encoding="utf-8"))["record_ids"]
        if gj.exists()
        else [
            "sc-796c056cd27c4167",
            "sc-2438a5933b0f5db1",
            "sc-26aa2adfaf277f30",
            "sc-7e4e483983b04ca5",
            "sc-a2ed0c333c005b26",
            "statute-contract-extract",
        ]
    )
    return GraphRetriever(LawGraph(eng, ids))


def load_rerankers(eng):
    p = config.ARTIFACTS / "task3" / "models" / "FROZEN.json"
    if not p.exists():
        return None, "No frozen rerankers found."
    fr = json.loads(p.read_text(encoding="utf-8"))
    backend = f"{eng.dense.backend}:{eng.dense.model_name if eng.dense.backend == 'st' else 'lsa'}"
    if fr["dense_backend"] != backend:
        return None, f"Backend mismatch: {fr['dense_backend']} vs {backend}."
    from vaidh.rerank import Scorer

    sc = {
        n: Scorer.from_json(json.loads((p.parent / m["file"]).read_text(encoding="utf-8")))
        for n, m in fr["models"].items()
    }
    return {"scorers": sc, "preferred": fr["preferred"], "dry_run": fr["dry_run_unchecked_labels"]}, ""


ws = get_workspace()

# Sidebar
if "scope" not in st.session_state:
    st.session_state.scope = MATTER_A
scope = st.sidebar.selectbox("Client folder", list(FOLDERS), format_func=FOLDERS.get, key="scope_select")
if st.session_state.scope != scope:
    for k in [k for k in st.session_state if k.startswith("out_")]:
        del st.session_state[k]
    get_fastpath().clear(st.session_state.scope)
    st.session_state.scope = scope

page = st.sidebar.radio("Screen", ["Documents", "Library search", "Review", "Meetings", "Dependability"])

with st.sidebar.expander("Demo data"):
    if st.button("Load assignment demo files"):
        M = config.DATA / "matters"
        for f in ("petition", "response_v1"):
            ws.import_file(M / "matter-a" / f"{f}.pdf", MATTER_A)
        for f in ("private_note", "response"):
            ws.import_file(M / "matter-b" / f"{f}.pdf", MATTER_B)
        row = next(r for r in load_split("public_eval") if r["source_file"].endswith("client_a_meeting.txt"))
        ws.register_meeting(MATTER_A, row, config.PACK / row["source_file"])
        n_ok = sum(r["ok"] for r in ws.import_public_samples())
        st.success(f"Loaded demo files ({n_ok}/4 public pages).")
    if st.button("Import corrected reply (response_v2.pdf)") and scope == MATTER_A:
        st.session_state["out_import"] = ws.import_file(config.DATA / "matters/matter-a/response_v2.pdf", MATTER_A)

st.title("Vaidh")
st.info(f"Scope: **{FOLDERS[scope]}** (isolated files, minutes, and cache; public law shared).")


def show_error(res: dict):
    e = res["error"]
    st.error(f"**{e['code']}** — {e['message']} (`{e['failed_step']}`)")
    st.caption(e["hint"])
    if res.get("limited_result"):
        st.warning(f"Limited result: {res['limited_result']}")


def show_png(pdf_path: str, page_text, start: int, end: int, page_no: int):
    st.image(
        render_page_png(pdf_path, page_no, span_boxes(page_text, start, end)),
        caption="Source highlight",
        width=680,
    )


# Documents
if page == "Documents":
    st.subheader("Documents")
    if "out_import" in st.session_state:
        r = st.session_state["out_import"]
        if not r["ok"]:
            show_error(r)
        else:
            st.success(f"{r['value']['decision']}: {r['value']['reason']}")
            if r["value"]["diff"]:
                st.code("\n".join(r["value"]["diff"]))

    up = st.file_uploader("Upload PDF", type=["pdf"])
    c1, c2 = st.columns(2)
    lang = c1.selectbox("Language", ["en", "hi"])
    mode = c2.selectbox("Text source", ["auto", "native", "ocr"])
    if up is not None and st.button("Import"):
        tmp = Path(tempfile.mkdtemp()) / up.name
        tmp.write_bytes(up.getvalue())
        st.session_state["out_import"] = ws.import_file(tmp, scope, lang=lang, mode=mode)
        st.rerun()

    docs = ws.documents(scope)
    if docs:
        st.dataframe(
            [
                {
                    "document": d["document_id"],
                    "version": d["version_id"],
                    "file": d["filename"],
                    "aliases": ", ".join(d["aliases"][1:]),
                    "current": "yes" if d["is_current"] else "",
                    "scope": d["scope"],
                }
                for d in docs
            ],
            use_container_width=True,
        )
        multi = sorted({d["document_id"] for d in docs if d["scope"] == scope and sum(x["document_id"] == d["document_id"] for x in docs) > 1})
        for did in multi:
            vs = [d["version_id"] for d in docs if d["document_id"] == did]
            cur = next(d["version_id"] for d in docs if d["document_id"] == did and d["is_current"])
            pick = st.radio(f"Active copy of {did}", vs, index=vs.index(cur), horizontal=True, key=f"sel_{did}")
            if pick != cur:
                ws.select_reply(scope, did, pick)
                st.rerun()

        mine = [d for d in docs if d["scope"] in (scope, PUBLIC)]
        if mine:
            sel = st.selectbox("Inspect copy", [f"{d['scope']}|{d['document_id']}@{d['version_id']}" for d in mine])
            dscope, rest = sel.split("|")
            did, vid = rest.split("@")
            v = ws.reg.get_version(dscope, did, vid, scope)
            pg = st.selectbox("Page", v.pages_processed)
            pt = ws.reg.page(v, pg)
            st.caption(f"Method: **{pt.method}** | {pt.quality.get('reason')}")
            ents = extract_entities(pt.text)
            if ents:
                labels = [f"{e.label}: {e.text} [{e.start}-{e.end}]" for e in ents]
                choice = st.selectbox("Highlight entity", labels)
                e = ents[labels.index(choice)]
                show_png(str(ws.reg.blob_path(v)), pt, e.start, e.end, pg)
            st.text_area("Page text", pt.text, height=180)
    else:
        st.caption("No documents yet — load demo data from the sidebar or upload a PDF.")

# Library search
elif page == "Library search":
    st.subheader("Library search (244 records)")
    eng, note, pubdocs = get_engine()
    cov = eng.coverage()
    st.caption(f"{cov['passages']} passages | {cov['dense']['model']} ({cov['dense']['dims']}d)")
    if note:
        st.warning(note)

    q = st.text_area("Question", "Can compensation for breach of contract be awarded without proof of actual loss?", height=75)
    c1, c2, c3, c4 = st.columns(4)
    method = c1.radio("Method", ["sparse", "dense", "hybrid"], index=2, horizontal=True)
    courts = sorted({d["court"] for d in pubdocs.values() if d["court"]})
    court = c2.selectbox("Court", ["(any)"] + courts)
    dto = c3.text_input("On or before (YYYY-MM-DD)", "")
    dtype = c4.selectbox("Type", ["(any)", "judgment", "statutory_extract"])

    c5, c6 = st.columns(2)
    use_graph = c5.checkbox("Graph expansion (top-3 preserved)")
    rr, rr_msg = load_rerankers(eng)
    use_rr = c6.checkbox("Rerank top-20", disabled=rr is None, help=rr_msg or None)
    f = Filters(None if court == "(any)" else court, None, dto or None, None if dtype == "(any)" else dtype)

    if st.button("Search"):
        fp = get_fastpath()
        t0 = time.perf_counter()
        with fp.request(scope):
            res = eng.search(q, method, k=20, filters=f, graph=get_graph() if use_graph else None)
            hits = res["hits"]
            if use_rr and rr:
                from vaidh.rerank import featurize

                mask, _ = eng.mask(f)
                X = featurize(eng, q, [h.idx for h in hits], eng._relevance(q, mask))
                sc = rr["scorers"][rr["preferred"]].score(X)
                hits = [hits[i] for i in np.argsort(-sc, kind="stable")]
        st.session_state["out_search"] = {
            "hits": [eng.describe(h) for h in hits[:10]],
            "seconds": time.perf_counter() - t0,
            "filter_report": res["filter_report"],
            "q": q,
            "dry": bool(rr and rr["dry_run"] and use_rr),
        }

    s = st.session_state.get("out_search")
    if s:
        st.caption(f"{len(s['hits'])} hits in {s['seconds'] * 1000:.0f} ms")
        if s["dry"]:
            st.warning("Reranker trained on unchecked labels (dry run).")
        for h in s["hits"][:6]:
            with st.expander(f"#{h['rank']} {h['title']} ({h['decision_date'] or 'n.d.'}){' · graph' if h['via_graph'] else ''}"):
                st.write(h["text"])
                st.caption(f"{h['document_id']} [{h['start']}-{h['end']}] | S:{h['ranks']['sparse']} D:{h['ranks']['dense']}")
        if st.button("Cited answer"):
            a = build_answer(eng, s["q"], s["hits"][:6])
            if a["status"] != "answered":
                st.warning(a["message"])
            else:
                for x in a["sentences"]:
                    st.write(f"{x['text']} **[{x['cite']}]**")

# Review
elif page == "Review":
    st.subheader("Review")
    mine = [d for d in ws.documents(scope) if d["scope"] == scope]
    ids = sorted({d["document_id"] for d in mine})
    if scope == MATTER_A and len(ids) >= 2:
        pet = next((i for i in ids if i.endswith("petition")), ids[0])
        rep = next((i for i in ids if i.endswith("response")), ids[-1])
        r = ws.payment_comparison(scope, pet, rep)
        if not r["ok"]:
            show_error(r)
        else:
            v = r["value"]
            st.dataframe(
                [
                    {
                        "field": x["field"],
                        "petition": x["petition"]["display"],
                        f"reply ({v['reply']['version']})": x["reply"]["display"],
                        "status": x["comparison"] + (" · FLAGGED" if x["flagged"] else ""),
                    }
                    for x in v["rows"]
                ],
                use_container_width=True,
            )
            cells = [(f"{x['field']} - {side}", x[side]) for x in v["rows"] for side in ("petition", "reply") if x[side]["uri"]]
            if cells:
                pick = st.selectbox("Evidence", [c[0] for c in cells])
                cell = dict(cells)[pick]
                op = ws.open_source(cell["uri"], scope)
                st.write(" ".join(op["quote"].split()))
                if op["notice"]:
                    st.warning(op["notice"])
                show_png(op["pdf_path"], op["page_text"], op["ref"].start, op["ref"].end, op["ref"].page)

    _, _, pubdocs = get_engine()
    claims = [json.loads(l) for l in open(config.DATA / "references/claim_checks.jsonl", encoding="utf-8")]
    chk = ClaimChecker(ws.reg, pubdocs, scope)
    cid = st.selectbox("Claim check", [f"{c['claim_id']}: {c['claim']}" for c in claims])
    c = claims[[f"{x['claim_id']}: {x['claim']}" for x in claims].index(cid)]
    if st.button("Check claim"):
        st.session_state["out_claim"] = chk.check(c["claim_id"], c["claim"], c["cited_evidence"]).to_dict()
    if st.session_state.get("out_claim"):
        o = st.session_state["out_claim"]
        st.markdown(f"**{o['decision'].upper()}** (`{o['category']}`) — {o['reason']}")

    inv = st.text_input("Invoice lookup", "INV-2026-017")
    if st.button("Check invoice"):
        st.session_state["out_inv"] = ws.ask_invoice(scope, inv)
    if st.session_state.get("out_inv"):
        r = st.session_state["out_inv"]
        if not r["ok"]:
            show_error(r)
        else:
            v = r["value"]
            st.write("Docs: " + ", ".join(f"{d['document_id']}@{d['version']}" for d in v["documents_used"]))
            st.dataframe(
                [{"doc": p["document"], "field": p["field"], "value": p["display"], "by": p["stated_by"]} for p in v["payment_statements"]],
                use_container_width=True,
            )

# Meetings
elif page == "Meetings":
    st.subheader("Meetings & minutes")
    meets = ws.meetings(scope)
    if not meets:
        st.caption("No meetings in this folder.")
    else:
        mid = st.selectbox("Meeting", meets)
        roles = st.radio("Roles", ["model", "gold_demo"], format_func=lambda x: "Fine-tuned model" if x == "model" else "DEMO ONLY: gold labels", horizontal=True)
        if st.button("Generate minutes"):
            st.session_state["out_minutes"] = ws.minutes(scope, mid, roles=roles)
        if st.session_state.get("out_minutes"):
            r = st.session_state["out_minutes"]
            if not r["ok"]:
                show_error(r)
            else:
                m = r["value"]
                st.markdown(render_markdown(m))
                st.dataframe(
                    [
                        {
                            "span": x["span_id"],
                            "speaker": x["speaker"],
                            "role": x["role"],
                            "conf": None if x["confidence"] is None else round(x["confidence"], 2),
                            "text": x["text"],
                        }
                        for x in m["span_roles"]
                    ],
                    use_container_width=True,
                )

# Dependability
else:
    st.subheader("Dependability")
    t1, t2, t3 = st.tabs(["Speed & memory", "Failure simulation", "Client isolation"])
    with t1:
        hw = hardware()
        st.caption(f"{hw['cpu']} · {hw['logical_cores']} cores · {hw['ram_gib']} GiB · GPU: {hw['gpu']}")
        saved = sorted((config.ARTIFACTS / "task5").glob("latency_*.md"))
        if saved:
            st.markdown(saved[-1].read_text(encoding="utf-8"))
        st.caption(f"RSS: {rss_mib() and round(rss_mib())} MiB | Peak: {peak_rss_mib() and round(peak_rss_mib())} MiB")
    with t2:
        c1, c2 = st.columns(2)
        if c1.button("Damaged PDF"):
            bad = Path(tempfile.mkdtemp()) / "scan_0042.pdf"
            bad.write_bytes(b"%PDF-1.4 damaged")
            st.session_state["out_fail1"] = ws.import_file(bad, scope)
        if c2.button("Missing meeting model"):
            meets = ws.meetings(scope)
            st.session_state["out_fail2"] = ws.minutes(scope, meets[0], roles="model", model_dir=Path(tempfile.mkdtemp()) / "missing") if meets else None
        for k in ("out_fail1", "out_fail2"):
            if st.session_state.get(k):
                show_error(st.session_state[k])
    with t3:
        other = MATTER_B if scope == MATTER_A else MATTER_A
        if st.button("Test cross-client access"):
            rows = []
            for name, fn in (
                ("transcript", lambda: ws.get_transcript(other, "any", scope)),
                ("cache", lambda: [ws.cache.get(scope, k) for k in ws.cache.keys(other)]),
                ("docs", lambda: [d for d in ws.documents(scope) if d["scope"] == other]),
            ):
                try:
                    out = fn()
                    rows.append({"attempt": name, "result": "denied" if not out else f"LEAK: {out}"})
                except Exception as e:  # noqa: BLE001
                    rows.append({"attempt": name, "result": f"refused ({type(e).__name__})"})
            st.dataframe(rows, use_container_width=True)