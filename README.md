# Vaidh - local legal workspace (Applied AI Developer Assignment, Exploration Lab IIT Kanpur)

Vaidh is a local app for a lawyer who works with several clients. It reads PDFs (native text and OCR, English and Hindi), keeps every extracted
value linked to its exact source, searches a 244-record legal library (Sparse / Dense / Hybrid search, a law-section graph, a trained
reranker, short cited answers), compares the two parties' payment statements and checks claims against their cited passages, labels the
role of every sentence in a meeting and writes minutes, and keeps each client's files, transcripts, minutes and cached results separate.
Everything runs on one computer. No paid API, no personal account, no key is needed.

Repository (optional): https://github.com/AasthaRai0/Vaidh &nbsp;<!-- delete this line if the repository is private -->

> Items written as **[FILL: ...]** are things only the author can measure or confirm. Replace each one before submitting.

## 1. What works, what does not (read this first)

| Task | Done | Not done / known limits |
|---|---|---|
| 1 Documents | Native text + OCR with word boxes; Hindi legacy-font detection; rule-based NER; duplicate / corrected-copy registry with version-pinned links; exact-offset chunking | Hindi OCR can damage reference IDs (repaired by a second English pass, see section 11); NER rules were tuned on the same documents they were scored on |
| 2 Search + graph | Sparse (BM25), Dense (all-MiniLM-L6-v2), Hybrid (rank fusion); filters; extractive cited answers; law-section graph | Passage-level scores are lower than document-level scores because a reference passage can straddle two chunks; the graph did not help on every question (section 11) |
| 3 Reranker | 83 human-checked pairs; two configurations (pointwise, pairwise) with one-change ablation; frozen before public evaluation | On the public cases the reranker did **not** improve Recall@5 (section 10); validation set is only a few questions |
| 4 Review + meetings | Payment comparison, claim checker, fine-tuned 12-role model, minutes | Minutes are only as good as the predicted roles: on Client A's meeting 29 of 45 predicted roles match the supplied labels (section 11) |
| 5 Dependability | Client separation, corrected-reply selection, one measured optimisation, failure handling | Separation is software scoping, not security |

## 2. Requirements

- Operating system I used: Windows (PowerShell). Also works on Linux / macOS. Python **[FILL: e.g. 3.11]**.
- Hardware I used: Intel CPU, 12 logical cores, 15.7 GiB RAM, **no GPU** on the laptop. The meeting model was trained on a Google Colab **Tesla T4 (15 GiB)**.
  A GPU is optional (it only speeds up embedding and training). Process memory after the search benchmark: about 620 MiB (the true peak is not reported on Windows without `psutil`).
- **Tesseract OCR with Hindi data** must be installed and on `PATH`
  - Windows: installer from UB-Mannheim, tick "Hindi" under additional languages, then check `tesseract --list-langs` shows `hin`
  - Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-hin`  |  macOS: `brew install tesseract tesseract-lang`
- Downloads (internet needed once, offline afterwards): `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB), `distilbert-base-uncased` (about 260 MB, only to retrain the meeting model), Python packages **[FILL: about N GB]**.
- Not needed: any API key, paid service or account.

## 3. Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell:  .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt      # optional: pip install psutil   (peak-RAM figure on Windows)
```

**Windows only - text encoding.** Windows defaults to cp1252 for text files, which breaks the JSON reports (Hindi text, dashes). Do one of:
`$env:PYTHONUTF8=1` in the PowerShell window before running anything (`set PYTHONUTF8=1` in cmd), **or** run `python scripts/fix_encoding.py`
once (it adds `encoding="utf-8"` to the file reads/writes; keeps `.bak` backups; safe to run twice).
If you see `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x97`, delete the affected file under `artifacts/` and rerun its script.

## 4. Where to put the supplied data (it is not included in this ZIP)

Unzip the student pack so that `Applied_AI_Student_Pack/data/...` sits next to this README, or point to it:
`export VAIDH_PACK=/path/to/Applied_AI_Student_Pack` (PowerShell: `$env:VAIDH_PACK="C:\path\to\Applied_AI_Student_Pack"`).

## 5. Run order and preparation time

Times are from my machine **[FILL / confirm each one]**.

| Step | Command | Time | Writes |
|---|---|---|---|
| Tests | `pytest -q tests` | [FILL] | - |
| Task 1 | `python scripts/task1_run.py` then `python scripts/task1_ocr_identifiers.py` | [FILL] | `artifacts/task1/` |
| Indexes + Task 2 | `python scripts/task2_eval.py` | [FILL] first run embeds 5,413 passages, later runs reuse the cache | `artifacts/task2/` |
| Verify relevance labels | `python scripts/task3_review.py` | [FILL] (I read every row) | `data_checked/reranker_pairs.jsonl` |
| Reranker training (freezes both models) | `python scripts/task3_train.py` | [FILL] | `artifacts/task3/models/` |
| Reranker public evaluation | `python scripts/task3_eval_public.py` | [FILL] | `artifacts/task3/results.md` |
| Meeting model | `python scripts/train_meeting.py` | about 66 s per epoch on a T4, 11 epochs in total (two learning rates) | `artifacts/meeting/` |
| Task 4 | `python scripts/task4_review.py` and `python scripts/task4_minutes.py` | [FILL] | `artifacts/task4/` |
| Task 5 | `python scripts/task5_dependability.py` and `python scripts/task5_measure.py --passes 5 --scaling` | [FILL] | `artifacts/task5/` |
| Facts for the written answers | `python scripts/answer_helpers.py all` | seconds | `artifacts/answer_facts.md` |
| Submission check | `python scripts/preflight_and_zip.py --run-tests` | [FILL] | - |

## 6. Run the app

```bash
streamlit run app.py
```
Sidebar: pick the client folder, press **Load assignment demo files** (Client A: petition, reply v1, meeting; Client B: private note, response), then
**Import corrected reply** to add `response_v2.pdf`. Screens: Documents, Library search, Review, Meetings, Dependability.
`VAIDH_DENSE=lsa streamlit run app.py` (PowerShell: `$env:VAIDH_DENSE="lsa"; streamlit run app.py`) forces an offline TF-IDF+SVD stand-in for Dense search; the app shows a warning whenever it is active, and no reported number uses it.

## 7. Reproduce the rerankers, the ablation and the meeting model

- **Rerankers.** `python scripts/task3_train.py` trains two configurations on the checked pairs: **pointwise** (logistic loss per row) and **pairwise**
  (RankNet loss on relevant-vs-irrelevant pairs of one question). The ablation changes only this objective; features, data, L2 grid and optimiser are identical.
  The L2 strength of each is chosen on held-out case families by validation MRR@5; both are then retrained on all checked rows and frozen:
  `artifacts/task3/models/reranker_pointwise.json`, `reranker_pairwise.json`, `FROZEN.json` (sha256 of both models and of the dataset).
  `python scripts/task3_eval_public.py` refuses to run if a model or the dataset changed after freezing. To rerun the ablation, rerun those two commands.
  Pairs: `data_checked/reranker_pairs.jsonl` - 87 AI-drafted rows, I verified each against its source passage, **4 were dropped** (83 remain) and **[FILL: n] labels were flipped**.
- **Meeting model.** `python scripts/train_meeting.py` fine-tunes `distilbert-base-uncased` as a 12-role span classifier. Smoke test:
  `python scripts/train_meeting.py --limit_meetings 6 --epochs 1 --lrs 5e-5 --out artifacts/meeting_smoke`.
  Initial (random 12-way head) vs fine-tuned scores, per-class precision/recall/F1, training log and predictions are in `artifacts/meeting/`.
  Weights: **[FILL: "included in this ZIP at artifacts/meeting/model" OR "hosted at <link>; download and unzip to artifacts/meeting/model"]**.

## 8. Reset the demo, re-run the checks

`python scripts/reset_demo.py` clears client folders, caches, diagnostics and the app workspace (it keeps source code, your reviewed labels and the data pack;
`--all` also deletes generated artifacts after asking). `pytest -q tests` runs the test suite (it passed in full on the development environment, **[FILL: N passed on my machine]**).
`python scripts/task5_dependability.py` runs the 22 scenario checks (corrected reply, client switch, failures).

## 9. Code map

| File | Purpose |
|---|---|
| `vaidh/pdfio.py`, `ner.py`, `ocrcheck.py` | text + OCR with word boxes, entity rules, identifier check/repair after OCR |
| `vaidh/registry.py`, `corpus.py` | document identity and versions, exact-offset chunks |
| `vaidh/search.py`, `answer.py`, `graph.py` | Sparse/Dense/Hybrid, cited answers, law-section graph |
| `vaidh/rerank.py` | checked-pair validation (leakage guards), features, two scorers |
| `vaidh/payments.py`, `claims.py` | payment fields and comparison, claim-vs-passage checker |
| `vaidh/meeting_data.py`, `meeting_model.py`, `minutes.py` | meeting input format, model loading, minutes rules |
| `vaidh/workspace.py`, `fastpath.py`, `sysinfo.py` | client scoping + cache + diagnostics, the optimisation, hardware/RAM helpers |
| `app.py` | Streamlit UI |
| `scripts/` | one script per task, `answer_helpers.py`, `preflight_and_zip.py`, `reset_demo.py`, `fix_encoding.py` |
| `tests/` | unit, scenario and headless UI tests |

## 10. Results (from my own runs)

These numbers come from the files in `artifacts/`. Public-evaluation metrics use the matching rule in section 12.

**Task 1.** 244 records, 1,000,000 words, 5,413 passages, 0 offset errors. English scan: CER 0.0 (exact 0.0063), "NOT fully paid" preserved.
Hindi scan: CER 0.013; reference ID damaged by OCR; after the English-pass repair CER 0.0 and the ID is preserved.
Hindi Act page 2: native text rejected (6.6% of words start with a vowel sign, expected about 0%), OCR used.
NER on 63 hand-written gold entities: micro F1 1.0 (optimistic: rules and gold list come from the same documents).

**Task 2** (10 public questions, all 244 records, Dense = all-MiniLM-L6-v2). **[FILL from artifacts/task2/results.md]**

| Method | mean Recall@5 | mean MRR@5 |
|---|---|---|
| Sparse | [FILL] | [FILL] |
| Dense | [FILL] | [FILL] |
| Hybrid | [FILL] | [FILL] |

Graph (Q01, Q03, Q09), links off vs on: **[FILL]**.

**Task 3** (Hybrid top-20 reordered, public cases, frozen models, preferred by validation: **pointwise**).

| Order | mean Recall@5 | mean MRR@5 | at 25% overlap (sensitivity) |
|---|---|---|---|
| Hybrid (original) | 0.600 | 0.417 | 0.800 / 0.553 |
| Pointwise reranker | 0.500 | 0.420 | 0.800 / 0.620 |
| Pairwise reranker | 0.500 | 0.420 | 0.800 / 0.603 |

The rerankers did not raise Recall@5 and changed MRR@5 by less than 0.01 at the strict 50% rule; the small gain appears only in the 25%-overlap sensitivity column.
With so few pairs and validation questions this is within noise. I report it as a neutral result.

**Task 4 claim checker.** 9 of 9 supplied claims decided as expected (3 of 3 supported accepted, 0 of 6 unsupported accepted); 13 of 14 extra paraphrases I wrote afterwards were right at first
and the one miss ("According to the reply, ...") was a safe `needs_review` that I then fixed.

**Task 4 meeting model** (Colab T4, `distilbert-base-uncased`, context window 350 characters left + 150 right, 192-token limit, nothing truncated).

| | public macro-F1 | public accuracy |
|---|---|---|
| Initial (random 12-way head) | 0.0115 | 0.0356 |
| Fine-tuned (learning rate 6e-5, best epoch 3, dev macro-F1 0.8376) | 0.8264 | 0.8131 |

Learning rates 3e-5 and 6e-5 were compared on the dev set only (best dev macro-F1 0.8257 vs 0.8376). Strongest roles: LEGAL_REFERENCE 1.00, OPEN_QUESTION 0.94, SCHEDULED_EVENT 0.94, DEADLINE 0.94, LEGAL_INTERPRETATION 0.93.
Weakest: DOCUMENT_STATUS F1 0.55 (recall 0.38), OTHER 0.61, FACT 0.65, DECISION 0.69.

**Task 5 optimisation.** Operation timed: Hybrid top-20 retrieval with filters plus reranker feature extraction, the ten public questions, full library (1,000,000 words),
50 requests per row, one process, no GPU, Intel CPU with 12 logical cores and 15.7 GiB RAM, Dense = all-MiniLM-L6-v2. Unit: milliseconds per request.

| Configuration | mean | median |
|---|---|---|
| A baseline (query vectors computed three times per request) | 142.81 | 126.91 |
| B change: compute each question's vectors once per request (new questions) | 57.09 | 55.52 |
| C same change, repeated questions (cache hits) | 11.99 | 8.12 |

Median speed-up B vs A: 2.29x, C vs A: 15.63x. Rankings and features are identical, Recall@5 / MRR@5 unchanged (0.600 / 0.417). Process memory 112 MiB before the index and 621 MiB after the runs;
the cache itself holds 0.41 MiB; a client switch reuses nothing. C is a cache, so it only helps when the same question repeats; B is the real saving. Peak-RAM is not available on Windows without `psutil`.

## 11. Unfinished work and known problems

- **Meeting minutes depend on the predicted roles.** On Client A's meeting 29 of 45 predicted roles agree with the supplied labels (public-set accuracy is higher, 0.813).
  Confident mistakes: the two sentences that state the original and corrected payment dates are predicted DEADLINE (confidence 1.00), the sentence "We have not agreed to send a demand letter ..." is predicted OTHER (0.54),
  so that decision is missing from the minutes (check `artifacts/task4/matter-a/minutes.md` for how the proposal is then shown), and several instruction or process sentences are predicted DECISION or ACTION_ITEM. The minutes list such cases under `warnings`; a person must read them. I did not hand-edit predictions.
- **Hindi OCR identifiers.** Tesseract read `OCR-2026-004` as `000२-2026-004` in my first test environment and as `0(7९-2026-004` on my Windows machine (the output depends on the Tesseract build); page-level CER stayed about 1.3%, so CER alone hid it.
  `vaidh/ocrcheck.py` detects lost reference IDs and repairs them from a second English-only OCR pass; it only handles IDs shaped LETTERS-YYYY-NNN.
- **Graph.** In my first offline run a graph link pushed the only correct passage out of the top five on Q01; I kept the guarded-slot rule (top 3 never touched) but this is a design choice, not a proven improvement. **[FILL: what happened in the final neural run]**
- **Passage vs document scores.** Several reference passages straddle two chunks, so each half fails the 50% overlap rule; document-level scores are higher. Overlapping chunks would help but change Task 1's chunking.
- **Reranker.** A 9-feature linear scorer over fixed embeddings: it cannot read the passage, only re-weight retrieval evidence. It can never recover a passage that is outside Hybrid's top 20. Validation had very few questions.
- **Claim checker.** The rules were written after reading the nine supplied claims, so 9/9 is optimistic; anything outside "<party> says/states ... amount/date" wording falls back to `needs_review`.
- **Payments.** One payment per document, INR amounts, English sentences. Multiple instalments are not added up.
- **Client separation is software scoping, not security.** No login, no encryption. Anyone who can read the `store/` folder can read every client's files.
- Client A's transcript contains no cancelled or revised decision; those code paths are tested on synthetic transcripts only.

## 12. Assumptions and decisions

- Offsets for client PDFs are zero-based code points into our canonical page text (NFKC words, newline between lines); corpus offsets are into the supplied text.
- Retrieval metrics match a retrieved passage to a reference iff same document and text version and character overlap is at least 50% of the shorter span. A 25% column is shown only as a sensitivity check.
- A filter on a field that a record lacks excludes the record; no filter never excludes anything (so a statute with no court is still found when no court is chosen).
- Hybrid = reciprocal rank fusion (k = 60) of the Sparse and Dense top-100 lists. Graph passages may only fill positions 4-5 and obey the same filters.
- A corrected copy = at least 85% similar text and shared reference IDs inside one client folder. The first copy stays current until the user selects another; the old copy and its links remain.
- Cache keys contain the client scope, the exact file bytes and (for minutes) the model hash, so a corrected file or another client never reuses an answer.
- Public evaluation questions and passages were never used for training or tuning; the leakage guards in `vaidh/rerank.py` check this automatically.

## 13. Reused libraries, models and AI help

Libraries: PyMuPDF, pytesseract + Tesseract, NumPy, SciPy, scikit-learn, sentence-transformers, transformers, PyTorch, Streamlit, pytest.
Pretrained models: `sentence-transformers/all-MiniLM-L6-v2`, `distilbert-base-uncased`. No external API is called.

AI help: I used an AI assistant (Claude, Anthropic) heavily. It wrote most of the code, tests and documentation and drafted the first 87 relevance pairs. I ran everything myself,
read and checked each drafted pair against its source passage (dropping 4 and flipping **[FILL: n]**), trained the meeting model on Colab, ran the evaluations on my machine and
wrote the numbers above from my own runs. **[CONFIRM / EDIT this paragraph so that it states exactly what you did and that you can explain and reproduce each result.]**
If new documents or questions are supplied in the interview, the frozen models and settings are used as they are; nothing is retrained.