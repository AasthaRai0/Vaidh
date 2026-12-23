"""Task 1 end-to-end: ingest PDFs, check text, OCR CER, NER P/R/F1, chunk the corpus.

    python scripts/task1_run.py            # resets store/, writes artifacts/task1/*
"""
import json, re, sys, time, unicodedata, difflib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import config
from vaidh.config import DATA, PACK, ARTIFACTS, MATTER_A, MATTER_B, SCOPE_PUBLIC
from vaidh.registry import Registry
from vaidh.pdfio import extract_page, ExtractionError, tesseract_languages
from vaidh.ner import extract_entities, meaning_check, LIMITATIONS
from vaidh.metrics import cer, entity_prf
from vaidh.corpus import load_documents, build_chunks, verify_chunks

OUT = ARTIFACTS / "task1"
OUT.mkdir(parents=True, exist_ok=True)
req = json.loads((DATA / "required_inputs.json").read_text(encoding="utf-8"))
report: dict = {"tesseract_languages": tesseract_languages()}

# ------------------------------------------------------------------ 1. registry / identity
reg = Registry(); reg.reset(); reg = Registry()
ingest_log = []
def ing(path, scope, **kw):
    try:
        r = reg.ingest(path, scope, **kw)
        ingest_log.append({"file": str(Path(path).relative_to(PACK)), "scope": scope, **r.__dict__})
    except ExtractionError as e:
        ingest_log.append({"file": str(Path(path).relative_to(PACK)), "scope": scope, "error": str(e), "step": e.step})

M = DATA / "matters"
for f in ["matter-a/petition.pdf", "matter-a/response_v1.pdf", "matter-a/response_v2.pdf"]:
    ing(M / f, MATTER_A)
for f in ["matter-b/private_note.pdf", "matter-b/response.pdf"]:
    ing(M / f, MATTER_B)
for s in req["pdf_processing_samples"]:
    ing(PACK / s["path"], SCOPE_PUBLIC, pages=s["pages"], lang=s["language"],
        synthetic=s.get("synthetic", False), note=f"processed pages {s['pages']} only")
ing(PACK / req["duplicate_check"]["alias"], SCOPE_PUBLIC, pages=[2], lang="hi")
report["ingest_log"] = ingest_log

# ------------------------------------------------------------------ 2. page text checks
pages = []
for s in req["pdf_processing_samples"]:
    for pg in s["pages"]:
        p = extract_page(str(PACK / s["path"]), pg, s["language"], "auto")
        pages.append({"file": s["path"], "page": pg, "method": p.method, "quality": p.quality,
                      "attempts": p.attempts, "chars": len(p.text), "preview": p.text[:200]})
report["page_extraction"] = pages

# English page 31 vs the supplied clean extract (sanity check of native extraction)
corpus = {d["document_id"]: d for d in load_documents()}
st = corpus["statute-contract-extract"]
pm = next(x for x in st["page_map"] if x["page"] == 31)
ref31 = st["text"][pm["offset_start"]:pm["offset_end"]]
mine31 = extract_page(str(PACK / "data/raw_pdfs/statute-contract_source_en.pdf"), 31, "en", "native").text
norm = lambda t: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t)).strip()
report["english_p31_vs_clean_extract"] = {
    "similarity": difflib.SequenceMatcher(None, norm(mine31), norm(ref31), autojunk=False).ratio(),
    "mine_chars": len(norm(mine31)), "ref_chars": len(norm(ref31))}

# ------------------------------------------------------------------ 3. OCR CER on the two synthetic scans
refs = {json.loads(l)["document_id"]: json.loads(l) for l in open(DATA / "references/ocr_ground_truth.jsonl", encoding="utf-8")}
ocr_rows = []
for key, rel, lang in [("controlled-ocr-en", "data/raw_pdfs/controlled_ocr_en_scan.pdf", "en"),
                       ("controlled-ocr-hi", "data/raw_pdfs/controlled_ocr_hi_scan.pdf", "hi")]:
    p = extract_page(str(PACK / rel), 1, lang, "auto")
    ref = refs[key]["reference_text"]
    row = {"doc": key, "method": p.method, "ok": p.quality.get("ok"), "reason": p.quality.get("reason")}
    if p.text:
        row |= {"cer_normalised": cer(p.text, ref, True), "cer_exact": cer(p.text, ref, False),
                "meaning": meaning_check(p.text, ref),
                "low_conf_words": [(p.text[w.start:w.end], w.conf) for w in p.words if w.conf is not None and w.conf < 70],
                "ocr_text": p.text}
    ocr_rows.append(row)
report["ocr_eval"] = {"n_pages": len(ocr_rows), "rows": ocr_rows,
                      "normalisation": "NFKC + collapse whitespace, applied to prediction and reference; exact CER also reported"}

# ------------------------------------------------------------------ 4. NER eval on hand-checked list
gold = json.loads((config.CHECKED / "entities_gold.json").read_text(encoding="utf-8"))["documents"]
ner_rows, all_pred, all_gold = [], [], []
for d in gold:
    text = (extract_page(str(PACK / d["source"]), d["page"], "en", "auto").text if d["text_from"] == "pdf"
            else refs[d["text_from"].split(":")[1]]["reference_text"])
    pred = [(e.text, e.label) for e in extract_entities(text)]
    g = [tuple(x) for x in d["entities"]]
    r = entity_prf(pred, g)
    all_pred += pred; all_gold += g
    ner_rows.append({"doc": d["id"], **{k: r[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn", "missed", "extra")}})
micro = entity_prf(all_pred, all_gold)
report["ner_eval"] = {"documents": len(gold), "gold_entities": len(all_gold), "rows": ner_rows,
                      "micro": {k: micro[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
                      "limitations": LIMITATIONS + [
                          "Gold list was written from the same documents the rules were tuned on: scores are optimistic (no held-out set).",
                          "On unseen judgments the REFERENCE_ID rule also fires on exhibit marks (PW-5, A-1) and ORG can absorb leading title words."]}

# ------------------------------------------------------------------ 5. corpus chunks
t = time.time()
docs = load_documents(); chunks = build_chunks(docs)
vr = verify_chunks(docs, chunks)
vr["seconds"] = round(time.time() - t, 2)
with open(OUT / "corpus_chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
report["chunking"] = vr

(OUT / "task1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: report[k] for k in ("english_p31_vs_clean_extract", "chunking")}, indent=1))
for r in ocr_rows:
    print(r["doc"], r["method"], "CER(norm)=", round(r.get("cer_normalised", {}).get("cer", -1), 4), "meaning_ok=", r.get("meaning", {}).get("meaning_preserved"), r.get("reason") if not r["ok"] else "")
print("NER micro", {k: round(v, 3) for k, v in report["ner_eval"]["micro"].items() if k in ("precision", "recall", "f1")})
for l in ingest_log: print(l["file"], "->", l.get("decision", l.get("error")), l.get("document_id", ""), l.get("version_id", ""))
