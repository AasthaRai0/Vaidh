"""Check that OCR keeps reference IDs (not only amounts/dates), and show the English-pass repair.
    python scripts/task1_ocr_identifiers.py   -> artifacts/task1/ocr_identifier_check.json
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.config import ARTIFACTS, DATA, PACK
from vaidh.metrics import cer
from vaidh.ocrcheck import identifier_check, repair_identifiers
from vaidh.pdfio import extract_page, ocr_page, open_pdf

refs = {json.loads(l)["document_id"]: json.loads(l)["reference_text"] for l in open(DATA / "references/ocr_ground_truth.jsonl", encoding="utf-8")}
rows = []
for key, rel, lang in (("controlled-ocr-en", "data/raw_pdfs/controlled_ocr_en_scan.pdf", "en"), ("controlled-ocr-hi", "data/raw_pdfs/controlled_ocr_hi_scan.pdf", "hi")):
    p = extract_page(str(PACK / rel), 1, lang, "auto"); ref = refs[key]
    row = {"doc": key, "method": p.method, "cer_before": cer(p.text, ref)["cer"], "identifiers_before": identifier_check(p.text, ref)}
    if lang == "hi":
        d = open_pdf(str(PACK / rel)); latin = ocr_page(d, 1, "en", rel).text; d.close()
        fixed, changes = repair_identifiers(p.text, latin)
        row |= {"repairs": changes, "cer_after": cer(fixed, ref)["cer"], "identifiers_after": identifier_check(fixed, ref), "text_after": fixed}
    rows.append(row)
(ARTIFACTS / "task1" / "ocr_identifier_check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
for r in rows:
    print(r["doc"], "| CER", round(r["cer_before"], 4), "| ids preserved:", r["identifiers_before"]["ids_preserved"], "| lost:", r["identifiers_before"]["lost"])
    if "repairs" in r:
        print("   repaired:", r["repairs"], "| CER after", round(r["cer_after"], 4), "| ids preserved:", r["identifiers_after"]["ids_preserved"])
