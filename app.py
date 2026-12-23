"""Vaidh - local legal workspace (Streamlit).

    streamlit run app.py
Environment: VAIDH_PACK=/path/to/Applied_AI_Student_Pack   VAIDH_DENSE=st|lsa (default st; falls back to lsa loudly)

Every client-specific action goes through vaidh.workspace.Workspace with the selected client folder; the page code
never touches another client's files. Switching the folder clears everything shown on screen.
"""
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st

from vaidh import config
from vaidh.answer import build_answer, derive_petition_question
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
st.set_page_config(page_title="Vaidh - legal workspace", layout="wide")


# ----------------------------------------------------------------------------------------------- shared resources
@st.cache_resource(show_spinner="Building Sparse and Dense indexes over all 244 records (first run downloads the embedding model)...")
def get_engine():
    docs = load_documents(); chunks = build_chunks(docs)
    want = os.environ.get("VAIDH_DENSE", "st"); note = ""
    try:
        eng = SearchEngine(docs, chunks, want)
    except Exception as e:                                             # noqa: BLE001
        if want != "st":
            raise
        note = f"Neural embedding model unavailable ({type(e).__name__}); Dense search is using the TF-IDF+SVD fallback, NOT embeddings."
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
    ids = json.loads(gj.read_text(encoding="utf-8"))["record_ids"] if gj.exists() else \
        ["sc-796c056cd27c4167", "sc-2438a5933b0f5db1", "sc-26aa2adfaf277f30", "sc-7e4e483983b04ca5", "sc-a2ed0c333c005b26", "statute-contract-extract"]
    return GraphRetriever(LawGraph(eng, ids))


def load_rerankers(eng):
    p = config.ARTIFACTS / "task3" / "models" / "FROZEN.json"
    if not p.exists():
        return None, "No frozen rerankers found (run scripts/task3_train.py)."
    fr = json.loads(p.read_text(encoding="utf-8"))
    backend = f"{eng.dense.backend}:{eng.dense.model_name if eng.dense.backend == 'st' else 'lsa'}"
    if fr["dense_backend"] != backend:
        return None, f"Rerankers were trained with '{fr['dense_backend']}' but this app uses '{backend}'."
    from vaidh.rerank import Scorer
    sc = {n: Scorer.from_json(json.loads((p.parent / m["file"]).read_text(encoding="utf-8"))) for n, m in fr["models"].items()}
    return {"scorers": sc, "preferred": fr["preferred"], "dry_run": fr["dry_run_unchecked_labels"]}, ""


ws = get_workspace()

# ----------------------------------------------------------------------------------------------- client folder
if "scope" not in st.session_state:
    st.session_state.scope = MATTER_A
scope = st.sidebar.selectbox("Client folder", list(FOLDERS), format_func=FOLDERS.get, key="scope_select")
if st.session_state.scope != scope:                                    # switching: nothing from the previous client stays on screen
    for k in [k for k in st.session_state if k.startswith("out_")]:
        del st.session_state[k]
    get_fastpath().clear(st.session_state.scope)
    st.session_state.scope = scope
page = st.sidebar.radio("Screen", ["Documents", "Library search", "Review", "Meetings", "Dependability"])
st.sidebar.caption("Public law is shared. This client's files, meetings, minutes and cached results are visible only in this folder.")
st.title("Vaidh")
st.info(f"Working in **{FOLDERS[scope]}**. Other clients' files, transcripts, minutes and cached results are not accessible from here.")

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
        st.success(f"Loaded petition + reply v1 + meeting for Client A; note + response for Client B; {n_ok}/4 public sample pages processed.")
    if st.button("Import corrected reply (response_v2.pdf) into Client A") and scope == MATTER_A:
        st.session_state["out_import"] = ws.import_file(config.DATA / "matters/matter-a/response_v2.pdf", MATTER_A)


def show_error(res: dict):
    e = res["error"]
    st.error(f"**{e['code']}** - {e['message']}")
    st.write(f"Failed step: `{e['failed_step']}`" + (f" (extraction step `{e['extraction_step']}`)" if e.get("extraction_step") else ""))
    st.write(f"What to do: {e['hint']}  |  Retry may help: {'yes' if e['retryable'] else 'no'}")
    with st.expander("Diagnostics (steps)"):
        st.json({"operation_id": res["op_id"], "steps": res["steps"]})
    if res.get("limited_result"):
        st.warning(f"Limited result: {res['limited_result']}")


def show_png(pdf_path: str, page_text, start: int, end: int, page_no: int):
    st.image(render_page_png(pdf_path, page_no, span_boxes(page_text, start, end)), caption="Highlighted on the original page", width=720)


# ================================================================================================ Documents
if page == "Documents":
    st.header("Documents")
    if "out_import" in st.session_state:
        r = st.session_state["out_import"]
        show_error(r) if not r["ok"] else st.success(f"{r['value']['decision']}: {r['value']['reason']}")
        if r["ok"] and r["value"]["diff"]:
            st.code("\n".join(r["value"]["diff"]))
    up = st.file_uploader("Upload a PDF into this client folder", type=["pdf"])
    c1, c2 = st.columns(2)
    lang = c1.selectbox("Language", ["en", "hi"]); mode = c2.selectbox("Text source", ["auto", "native", "ocr"])
    if up is not None and st.button("Import"):
        tmp = Path(tempfile.mkdtemp()) / up.name; tmp.write_bytes(up.getvalue())
        st.session_state["out_import"] = ws.import_file(tmp, scope, lang=lang, mode=mode)
        st.rerun()
    docs = ws.documents(scope)
    if docs:
        st.dataframe([{"document": d["document_id"], "version": d["version_id"], "file": d["filename"], "also uploaded as": ", ".join(d["aliases"][1:]),
                       "current": "yes" if d["is_current"] else "", "scope": d["scope"]} for d in docs])
        multi = sorted({d["document_id"] for d in docs if d["scope"] == scope and sum(x["document_id"] == d["document_id"] for x in docs) > 1})
        for did in multi:
            vs = [d["version_id"] for d in docs if d["document_id"] == did]
            cur = next(d["version_id"] for d in docs if d["document_id"] == did and d["is_current"])
            pick = st.radio(f"Use which copy of {did}?", vs, index=vs.index(cur), horizontal=True, key=f"sel_{did}")
            if pick != cur:
                ws.select_reply(scope, did, pick); st.rerun()
        st.subheader("Read a document and open an entity in its source")
        mine = [d for d in docs if d["scope"] in (scope, PUBLIC)]
        if mine:
            sel = st.selectbox("Document copy (public sample pages and this client's files)", [f"{d['scope']}|{d['document_id']}@{d['version_id']}" for d in mine])
            dscope, rest = sel.split("|"); did, vid = rest.split("@")
            v = ws.reg.get_version(dscope, did, vid, scope)
            pg = st.selectbox("Page", v.pages_processed)
            pt = ws.reg.page(v, pg)
            st.caption(f"Extracted by **{pt.method}**; quality: {pt.quality.get('reason')}")
            ents = extract_entities(pt.text)
            labels = [f"{e.label}: {e.text}  [{e.start}-{e.end}]" for e in ents]
            if ents:
                choice = st.selectbox("Entity (amount / date / law reference / reference id / organisation)", labels)
                e = ents[labels.index(choice)]
                show_png(str(ws.reg.blob_path(v)), pt, e.start, e.end, pg)
            st.text_area("Page text", pt.text, height=200)
    else:
        st.write("No documents in this folder yet - use the sidebar 'Load assignment demo files' or upload a PDF.")

# ================================================================================================ Library search
elif page == "Library search":
    st.header("Legal library search (public law, all 244 records)")
    eng, note, pubdocs = get_engine()
    cov = eng.coverage()
    st.caption(f"Sparse index: {cov['sparse']['records']} records / {cov['sparse']['words']:,} words | Dense index: {cov['dense']['records']} records / "
               f"{cov['dense']['words']:,} words ({cov['dense']['model']}, {cov['dense']['dims']} dims) | {cov['passages']} passages")
    if note:
        st.warning(note)
    q = st.text_area("Question", "Can compensation for breach of contract be awarded without proof of actual loss?")
    c1, c2, c3, c4 = st.columns(4)
    method = c1.radio("Method", ["sparse", "dense", "hybrid"], index=2, horizontal=True)
    courts = sorted({d["court"] for d in pubdocs.values() if d["court"]})
    court = c2.selectbox("Court", ["(any)"] + courts); dto = c3.text_input("Decided on or before (YYYY-MM-DD)", "")
    dtype = c4.selectbox("Type", ["(any)", "judgment", "statutory_extract"])
    c5, c6 = st.columns(2)
    use_graph = c5.checkbox("Use law-section graph (adds passages, never reorders the top 3)")
    rr, rr_msg = load_rerankers(eng)
    use_rr = c6.checkbox("Rerank the top 20 with the trained reranker", disabled=rr is None, help=rr_msg or None)
    if rr_msg:
        c6.caption(rr_msg)
    f = Filters(None if court == "(any)" else court, None, dto or None, None if dtype == "(any)" else dtype)
    st.caption(f"Filters: {f.describe()}. A filter on a field a record lacks excludes that record; no filter never excludes.")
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
        st.session_state["out_search"] = {"hits": [eng.describe(h) for h in hits[:10]], "seconds": time.perf_counter() - t0,
                                          "filter_report": res["filter_report"], "graph": res["graph_info"], "q": q, "dry": bool(rr and rr["dry_run"] and use_rr)}
    s = st.session_state.get("out_search")
    if s:
        st.write(f"{len(s['hits'])} results in {s['seconds'] * 1000:.0f} ms.")
        if s["dry"]:
            st.warning("The reranker was trained on UNCHECKED labels (dry run).")
        fr = s["filter_report"]
        if fr["excluded_docs_missing_metadata"]:
            st.info(f"Excluded for missing metadata under this filter: {', '.join(fr['excluded_docs_missing_metadata'][:5])}")
        for h in s["hits"][:6]:
            with st.expander(f"#{h['rank']} {h['title']} ({h['court'] or 'no court'}, {h['decision_date'] or 'no date'}){' - via graph' if h['via_graph'] else ''}"):
                st.write(h["text"])
                st.caption(f"{h['document_id']} chars {h['start']}-{h['end']} | Sparse rank {h['ranks']['sparse']}, Dense rank {h['ranks']['dense']}")
                if h["source"]["kind"] == "pdf" and h["source"]["pdf"]:
                    st.image(render_page_png(str(config.PACK / h["source"]["pdf"]), h["source"]["pdf_page"]), caption=f"Original PDF page {h['source']['pdf_page']}", width=520)
                if h["graph_path"]:
                    st.json(h["graph_path"])
        if s["graph"] and (s["graph"]["notes"] or s["graph"]["blocked_by_filter"]):
            st.caption(f"Graph notes: {s['graph']['notes']}; passages blocked by filters: {len(s['graph']['blocked_by_filter'])}")
        if st.button("Write a cited answer from these results"):
            a = build_answer(eng, s["q"], s["hits"][:6])
            if a["status"] != "answered":
                st.warning(a["message"])
            else:
                for x in a["sentences"]:
                    st.write(f"{x['text']} **[{x['cite']}]**" + (" *(limiting evidence)*" if x["label"] == "limiting" else ""))
                st.caption(a["note"] + " " + a["disclaimer"])
                for c in a["citations"]:
                    st.caption(f"[{c['cite']}] {c['title']} ({c['decision_date'] or 'n.d.'}) {c['document_id']} chars {c['start']}-{c['end']}")

    if scope == MATTER_A and any(d["document_id"].endswith("petition") and d["scope"] == scope for d in ws.documents(scope)):
        st.divider()
        st.subheader("Research from the client's petition")
        pet_id = next(d["document_id"] for d in ws.documents(scope) if d["document_id"].endswith("petition") and d["scope"] == scope)
        if st.button("Derive the research question from the petition"):
            st.session_state["out_petq"] = ws.petition_research_inputs(scope, pet_id)
        pq = st.session_state.get("out_petq")
        if pq:
            if not pq["ok"]:
                show_error(pq)
            else:
                v = pq["value"]
                st.write(f"**Question** (from {v['petition']['document_id']}@{v['petition']['version']}): {v['question']}")
                st.caption(f"Basis sentence: {' '.join(v['basis']['issue_sentence'].split())} | context used: {v['basis']['context']}")
                st.caption(f"Client's position for the answer: {v['client_position']}. Counter-evidence is searched separately.")
                if st.button("Search with the petition question (Supreme Court of India)"):
                    fp = get_fastpath(); f10 = Filters(court="Supreme Court of India")
                    with fp.request(scope):
                        res = eng.search(v["search_query"], "hybrid", k=20, filters=f10, graph=get_graph() if use_graph else None)
                        hits = res["hits"]
                        if use_rr and rr:
                            from vaidh.rerank import featurize
                            mask, _ = eng.mask(f10)
                            X = featurize(eng, v["search_query"], [h.idx for h in hits], eng._relevance(v["search_query"], mask))
                            hits = [hits[i] for i in np.argsort(-rr["scorers"][rr["preferred"]].score(X), kind="stable")]
                        cres = eng.search(v["counter_query"], "hybrid", k=6, filters=f10)
                    top = [eng.describe(h) for h in hits[:6]]
                    ans = build_answer(eng, v["search_query"], top, petition=True, counter_hits=[eng.describe(h) for h in cres["hits"]], counter_query=v["counter_query"])
                    st.session_state["out_petans"] = {"answer": ans, "top": top, "graph": res["graph_info"]}
        pa = st.session_state.get("out_petans")
        if pa and scope == MATTER_A:
            a = pa["answer"]
            if a["status"] != "answered":
                st.warning(a["message"])
            else:
                for x in a["sentences"]:
                    st.write(f"{x['text']} **[{x['cite']}]**" + (" - *evidence that LIMITS the client's position*" if x["label"] == "limiting" else ""))
                for c in a["citations"]:
                    st.caption(f"[{c['cite']}] {c['title']} ({c['decision_date'] or 'n.d.'}) {c['document_id']} chars {c['start']}-{c['end']}")
                st.caption(a["note"] + " " + a["disclaimer"])
            st.write("Top passages: " + "; ".join(f"#{h['rank']} {h['title'][:38]}{' (graph)' if h['via_graph'] else ''}" for h in pa["top"]))
            if pa["graph"] and pa["graph"]["nodes_used"]:
                st.caption(f"Graph nodes used: {list(pa['graph']['nodes_used'])}; blocked by filters: {len(pa['graph']['blocked_by_filter'])}")

# ================================================================================================ Review
elif page == "Review":
    st.header("Review: payments, claims, invoice question")
    mine = [d for d in ws.documents(scope) if d["scope"] == scope]
    ids = sorted({d["document_id"] for d in mine})
    if scope == MATTER_A and len(ids) >= 2:
        pet = next((i for i in ids if i.endswith("petition")), ids[0]); rep = next((i for i in ids if i.endswith("response")), ids[-1])
        cur = ws.reg.current_version(scope, rep)
        st.write(f"Comparing **{pet}** with the selected copy of **{rep}: {cur}** (change it on the Documents screen).")
        r = ws.payment_comparison(scope, pet, rep)
        if not r["ok"]:
            show_error(r)
        else:
            v = r["value"]
            st.dataframe([{"field": x["field"], "petition (petitioner's assertion)": x["petition"]["display"],
                           f"reply {v['reply']['version']} (respondent's assertion)": x["reply"]["display"],
                           "comparison": x["comparison"] + (" - FLAGGED" if x["flagged"] else "")} for x in v["rows"]])
            st.caption(v["caveat"] + f"  (result {'reused from the client cache' if v['cache'] == 'hit' else 'computed now'})")
            if v["reply"]["other_versions"]:
                st.caption(f"Other copies of the reply exist: {', '.join(v['reply']['other_versions'])}.")
            cells = [(f"{x['field']} - {side}", x[side]) for x in v["rows"] for side in ("petition", "reply") if x[side]["uri"]]
            if cells:
                pick = st.selectbox("Open the evidence for", [c[0] for c in cells])
                cell = dict(cells)[pick]
                op = ws.open_source(cell["uri"], scope)
                st.write(f"**{op['label']}** - stated by {cell['stated_by']}")
                st.write(" ".join(op["quote"].split()))
                st.caption(cell["note"])
                if op["notice"]:
                    st.warning(op["notice"])
                show_png(op["pdf_path"], op["page_text"], op["ref"].start, op["ref"].end, op["ref"].page)
    else:
        st.write("The payment comparison needs a petition and a reply in the selected client folder (Client A with the demo files).")
    st.subheader("Does the cited passage support the claim?")
    _, _, pubdocs = get_engine()
    claims = [json.loads(l) for l in open(config.DATA / "references/claim_checks.jsonl", encoding="utf-8")]
    chk = ClaimChecker(ws.reg, pubdocs, scope)
    cid = st.selectbox("Claim", [f"{c['claim_id']}: {c['claim']}" for c in claims])
    c = claims[[f"{x['claim_id']}: {x['claim']}" for x in claims].index(cid)]
    if st.button("Check this claim"):
        st.session_state["out_claim"] = chk.check(c["claim_id"], c["claim"], c["cited_evidence"]).to_dict()
    o = st.session_state.get("out_claim")
    if o:
        st.markdown(f"**{o['decision'].upper()}** - {o['category']}")
        st.write(o["reason"])
        if o["evidence_text"]:
            st.caption("Cited passage as stored: " + " ".join(o["evidence_text"].split()))
        st.json(o["checks"])
    if st.button("Run all nine and score (uses the assignment's reference file for scoring only)"):
        res = [chk.check(x["claim_id"], x["claim"], x["cited_evidence"]) for x in claims]
        sc = score_claims(res, claims)
        st.write(f"Accuracy {sc['accuracy']:.0%} ({sc['correct']}/9), false acceptance {sc['false_accepts']}, needs review {sc['needs_review_count']}")
        st.dataframe([{k: r[k] for k in ("claim_id", "decision", "expected", "correct")} for r in sc["rows"]])
        st.caption("Selected folder is " + FOLDERS[scope] + (": C07 cites the other client's folder and is blocked." if scope == MATTER_A else ": claims citing Client A's files are blocked."))
    st.subheader("Ask this client's files about an invoice")
    inv = st.text_input("Invoice reference", "INV-2026-017")
    if st.button("Answer from this client's documents"):
        st.session_state["out_inv"] = ws.ask_invoice(scope, inv)
    r = st.session_state.get("out_inv")
    if r:
        if not r["ok"]:
            show_error(r)
        else:
            v = r["value"]
            st.write("Documents used: " + (", ".join(f"{d['document_id']}@{d['version']}" for d in v["documents_used"]) or "none"))
            st.dataframe([{"document": p["document"], "field": p["field"], "value": p["display"], "stated by": p["stated_by"]} for p in v["payment_statements"]])
            st.dataframe([{"document": t["document"], "invoice amount": t["invoice_amount"], "sentence": t["sentence"]} for t in v["invoice_amounts"]])
            st.caption(v["caveat"])

# ================================================================================================ Meetings
elif page == "Meetings":
    st.header("Meetings and minutes")
    meets = ws.meetings(scope)
    if not meets:
        st.write("No meetings in this client folder.")
    else:
        mid = st.selectbox("Meeting", meets)
        roles = st.radio("Role source", ["model", "gold_demo"], format_func=lambda x: "Fine-tuned model" if x == "model" else "DEMO ONLY: supplied gold labels (not predictions)", horizontal=True)
        if st.button("Generate minutes"):
            st.session_state["out_minutes"] = ws.minutes(scope, mid, roles=roles)
        r = st.session_state.get("out_minutes")
        if r:
            if not r["ok"]:
                show_error(r)
            else:
                m = r["value"]
                st.caption(f"Roles from `{m['role_source']}` | result {'reused from the client cache' if m['cache'] == 'hit' else 'computed now'}")
                st.subheader("Predicted semantic role of every span")
                st.dataframe([{"span": x["span_id"], "speaker": x["speaker"], "role": x["role"],
                               "confidence": None if x["confidence"] is None else round(x["confidence"], 2), "text": x["text"]} for x in m["span_roles"]])
                st.subheader("Generated minutes")
                st.markdown(render_markdown(m))
                with st.expander("Structured minutes (JSON, every item has its source span)"):
                    st.json(m)

# ================================================================================================ Dependability
else:
    st.header("Dependability")
    t1, t2, t3, t4 = st.tabs(["Speed and memory", "Simulate a failure", "Client switch", "Growth"])
    with t1:
        hw = hardware()
        st.write(f"Hardware: {hw['cpu']}, {hw['logical_cores']} logical cores, {hw['ram_gib']} GiB RAM, GPU: {hw['gpu']}. Single process.")
        saved = sorted((config.ARTIFACTS / "task5").glob("latency_*.md"))
        if saved:
            st.markdown(saved[-1].read_text(encoding="utf-8"))
        else:
            st.write("No saved measurement yet - run `python scripts/task5_measure.py` or use the live check below.")
        st.subheader("Live check (2 passes over the ten public questions, this machine)")
        if st.button("Measure now"):
            from vaidh.answer import derive_petition_question as dpq
            from vaidh.pdfio import extract_page
            from vaidh.rerank import featurize
            from vaidh.search import load_eval
            eng, _, _ = get_engine(); fp = get_fastpath(); qs, _r = load_eval()
            dq = dpq(extract_page(str(config.DATA / "matters/matter-a/petition.pdf"), 1, "en", "auto").text)
            def req(q):
                text = dq["search_query"] if q["query_id"] == "Q10" else q["question"]; flt = Filters.from_query(q)
                with fp.request(scope):
                    res = eng.search(text, "hybrid", k=20, filters=flt); mask, _m = eng.mask(flt)
                    featurize(eng, text, [h.idx for h in res["hits"]], eng._relevance(text, mask))
            fp.disable(); base = []
            for _ in range(2):
                for q in qs:
                    t0 = time.perf_counter(); req(q); base.append((time.perf_counter() - t0) * 1000)
            fp.enable(); fp.clear(); opt = []
            for _ in range(2):
                for q in qs:
                    fp.clear(); t0 = time.perf_counter(); req(q); opt.append((time.perf_counter() - t0) * 1000)
            fp.clear(); warm = []
            for _ in range(2):
                for q in qs:
                    t0 = time.perf_counter(); req(q); warm.append((time.perf_counter() - t0) * 1000)
            st.dataframe([{"configuration": n, **summarize_ms(v)} for n, v in (("baseline", base), ("optimised, new questions", opt), ("optimised, repeated questions (cache)", warm))])
            st.caption(f"RAM now {rss_mib() and round(rss_mib())} MiB, peak {peak_rss_mib() and round(peak_rss_mib())} MiB; cache {fp.stats()['bytes'] / 2**20:.2f} MiB. Rankings are unchanged (see scripts/task5_measure.py for the equality check).")
    with t2:
        st.write("These run the real code paths and show what a user sees.")
        c1, c2 = st.columns(2)
        if c1.button("Upload a damaged PDF"):
            bad = Path(tempfile.mkdtemp()) / "scan_0042.pdf"; bad.write_bytes(b"%PDF-1.4 damaged")
            st.session_state["out_fail1"] = ws.import_file(bad, scope)
        if c2.button("Make the meeting model unavailable"):
            meets = ws.meetings(scope)
            st.session_state["out_fail2"] = ws.minutes(scope, meets[0], roles="model", model_dir=Path(tempfile.mkdtemp()) / "missing") if meets else None
            if not meets:
                st.info("This client folder has no meeting; switch to Client A.")
        for k in ("out_fail1", "out_fail2"):
            if st.session_state.get(k):
                show_error(st.session_state[k])
        with st.expander("Diagnostics log for this client folder (last 8 operations; ids, steps, no document text)"):
            st.json(ws.diag.tail(8, scope))
    with t3:
        st.write(f"Current folder: **{FOLDERS[scope]}**. These attempts try to reach the *other* client's items.")
        other = MATTER_B if scope == MATTER_A else MATTER_A
        if st.button("Try to read the other client's data"):
            rows = []
            for name, fn in (("meeting transcript", lambda: ws.get_transcript(other, "any", scope)),
                             ("cached results", lambda: [ws.cache.get(scope, k) for k in ws.cache.keys(other)]),
                             ("document list", lambda: [d for d in ws.documents(scope) if d["scope"] == other])):
                try:
                    out = fn(); rows.append({"attempt": name, "result": "denied" if not out else f"LEAK: {out}"})
                except Exception as e:                                  # noqa: BLE001
                    rows.append({"attempt": name, "result": f"refused ({type(e).__name__}): {e}"})
            st.dataframe(rows)
    with t4:
        saved = sorted((config.ARTIFACTS / "task5").glob("measure_*.json"))
        if saved:
            d = json.loads(saved[-1].read_text(encoding="utf-8"))
            if "scaling" in d:
                st.dataframe(d["scaling"]["points"])
                st.write("Linear extrapolation to 10M words:", d["scaling"]["linear_extrapolation_to_10M_words"])
        st.markdown("**What slows first** (from the measurements): Dense query scoring grows with the number of passages and with the "
                    "encoder; index building (embedding every passage) is the largest one-off cost; Sparse query time barely moves. "
                    "A GPU would speed up embedding (indexing and encoding queries), not BM25, filters or the claim/minutes rules; "
                    "at much larger scale the Dense matrix product would move to an approximate-nearest-neighbour index.")
