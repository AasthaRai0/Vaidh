# Vaidh – Applied AI assignment (work in progress)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install tesseract-ocr tesseract-ocr-hin      # OCR + Hindi data (see requirements.txt for macOS/Windows)
export VAIDH_PACK=/path/to/Applied_AI_Student_Pack     # unzipped pack (default: ./Applied_AI_Student_Pack)
```

## What exists so far
| Step | Command | Output |
|---|---|---|
| Task 1 (PDF text, OCR, NER, registry, chunks) | `python scripts/task1_run.py` | `artifacts/task1/task1_report.json`, `corpus_chunks.jsonl` |
| Tests (identity, corrected copy, client isolation, chunk offsets) | `pytest -q tests` | 9 tests |
| Task 4 meeting model (initial vs fine-tuned) | `python scripts/train_meeting.py` | `artifacts/meeting/{model, meeting_eval.json, predictions_*.jsonl, training_log.jsonl}` |
| Smoke test of the training script (~2 min) | `python scripts/train_meeting.py --limit_meetings 6 --epochs 1 --lrs 5e-5 --out artifacts/meeting_smoke` | |
| Reset demo | `python -c "from vaidh.registry import Registry; Registry().reset()"` | clears `store/` |

## Code map
- `vaidh/pdfio.py` – native text + OCR, char→bbox map, corruption checks (incl. Hindi legacy-font check), page highlight rendering.
- `vaidh/ner.py` – rule NER (AMOUNT, DATE, LAW_REF, REFERENCE_ID, ORG) + critical-word (not/only/…) checks.
- `vaidh/registry.py` – identical / same-content / corrected-copy / new-document decisions, version-pinned source links, `select_current`, scope-checked access (`AccessDenied`), `cache_key`.
- `vaidh/corpus.py` – paragraph/clause-aware chunking with exact offsets; statute chunks never cross a PDF page.
- `vaidh/meeting_data.py`, `vaidh/meeting_model.py`, `scripts/train_meeting.py` – Task 4 classifier.
- `data_checked/entities_gold.json` – hand-checked entity list (re-verify it yourself).

## Assumptions / decisions
- Offsets for client PDFs are into our canonical page text (NFKC words, `\n` between lines), not into another extractor's text.
- A corrected copy = ≥85% text similarity **and** ≥50% shared reference IDs within the same scope. Scopes are never compared with each other.
- The first ingested copy stays "current" until the user calls `select_current`.
- Meeting context rule: 350 chars left + 150 chars right from the real transcript, target marked `[[ speaker: span ]]`.

## Not done yet
Task 2 (Sparse/Dense/Hybrid, answers, graph), Task 3 (60 pairs + reranker), Task 4 payment comparison/claim checker/minutes, Task 5 measurements, Streamlit UI, report, video, handwritten answers.

## Verified vs not verified (honest status)
- Verified in a sandbox: Task 1 pipeline + tests (English scan CER 0.0%, Hindi scan CER 1.3% with tesseract-ocr-hin 4.1 data; your numbers may differ slightly with other tessdata).
- NOT run: `train_meeting.py` (no torch/HF access in the sandbox). Run the smoke test first and fix anything it prints.
- NER F1 = 1.0 on the checked list is optimistic (list written from the same documents the rules were tuned on).
