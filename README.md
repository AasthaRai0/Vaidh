# Vaidh - a local legal workspace

*Applied AI Developer Assignment - Exploration Lab, IIT Kanpur.* Repository: https://github.com/AasthaRai0/Vaidh

---

## 1. In simple words (read this first)

**The problem.** A lawyer has several clients. For each client there are PDFs (petitions, replies, notes), a meeting transcript, and a big library of
court judgments and law texts to search. Four things go wrong easily: a scanned PDF is read badly, the lawyer cannot find the right judgment,
two documents say different things about a payment, and one client's private file leaks into another client's work.

**What Vaidh does.** It is a small app that runs on one computer (no internet service, no paid API) and helps with exactly these things:

1. **Reads PDFs** - normal text or scanned pages (English and Hindi) - and remembers where every amount, date and name came from, so one click shows it highlighted on the original page.
2. **Searches 244 legal records (1,000,000 words)** in three ways (keywords, meaning, and both together), applies court/date filters, and writes a short answer that quotes its sources.
3. **Compares two documents.** For a petition and a reply it shows *payment status, amount received, date of payment* side by side. If a document does not say the date, the app shows **"missing"** and never guesses.
4. **Checks claims.** Given a sentence like "The reply says INR 480,000 was paid on 28 March" and the passage that is supposed to prove it, it says *supported*, *unsupported* or *needs review* - and explains why.
5. **Understands meetings.** A trained model labels every sentence of a meeting (decision, action item, deadline, risk...) and the app turns that into minutes. An owner or deadline is written only if the meeting actually said it.
6. **Keeps clients apart.** Client A's files, transcript, minutes and saved results cannot be opened from Client B's folder.

**A small example from the demo data.** Client A's lawyer uploads the petition and the reply. The reply is later corrected (a new file says the payment was on *30 March*, not *28 March*).
The app stores both copies, lets the lawyer choose the corrected one as "current", and shows 30 March. An old citation that pointed to the first reply still opens the old sentence
(28 March) and shows a note: "a newer copy exists". Then the lawyer switches to Client B and asks about the same invoice number: the answer uses only Client B's files.

## 2. How it fits together

```
 PDF file --> read text (normal or OCR) --> registry: is it a duplicate? a corrected copy? --> split into passages
                                                                                               |
 Legal library (244 records) ----> passages ----> Keyword search + Meaning search + Both ----> (law-section graph, trained reranker) ----> short cited answer
 Client documents ---------------> payment comparison ---> claim checker
 Meeting transcript -------------> role model (DistilBERT) ---> minutes
 Everything a client sees or saves goes through one "Workspace" that knows which client folder is selected, caches safely, and turns failures into clear messages.
```

| Part (assignment task) | In plain words | Main files |
|---|---|---|
| 1. Documents | Read PDFs, find amounts/dates/laws, detect duplicates and corrected copies, cut the library into passages | `vaidh/pdfio.py`, `ner.py`, `ocrcheck.py`, `registry.py`, `corpus.py` |
| 2. Search | Keyword search (BM25), meaning search (embeddings), both together (rank fusion), filters, cited answers, a graph linking judgments to law sections | `vaidh/search.py`, `answer.py`, `graph.py` |
| 3. Reranker | A small trained model that re-orders the top 20 search results; two versions compared | `vaidh/rerank.py`, `scripts/task3_*.py` |
| 4. Review + meetings | Payment comparison, claim checker, meeting-role model, minutes | `vaidh/payments.py`, `claims.py`, `minutes.py`, `meeting_*.py` |
| 5. Dependability | Client separation, corrected-reply selection, one speed-up, clear error handling | `vaidh/workspace.py`, `fastpath.py`, `app.py` |

## 3. The app - five screens (`streamlit run app.py`)

- **Documents** - upload a PDF, see if it is a duplicate / corrected copy, choose which copy is "current", click an amount or date and see it highlighted on the page.
- **Library search** - type a question, pick keyword / meaning / both, set court and date filters, optionally turn on the graph and the trained reranker, and press "Write a cited answer".
- **Review** - the payment table (petition vs reply), open the evidence sentence, check the nine sample claims, or ask "what do this client's files say about invoice INV-2026-017?".
- **Meetings** - generate minutes for Client A's meeting from the trained model's predictions. Every line links to the exact transcript sentence.
- **Dependability** - measure speed and memory live, simulate a damaged PDF and a missing model (clear error + diagnostics), try to read the other client's data (refused).

## 4. Results (all numbers come from my own runs, files are in `artifacts/`)

Setup: Windows laptop, Python 3.11.9, Intel CPU with 12 logical cores, 15.7 GiB RAM, no GPU. The meeting model was trained on a Google Colab Tesla T4.
Search "meaning" model: `all-MiniLM-L6-v2`. Test status: **89 tests pass** on my laptop (about 2.5 minutes). The submission check (`preflight_and_zip.py`) shows 0 failures.

### 4.1 Reading documents (Task 1)
| What was measured | Result | What it means |
|---|---|---|
| Library indexed | 244 of 244 records, 1,000,000 words, 5,413 passages, 0 offset errors | Every passage can be traced back to its exact place in the source text |
| English scan (OCR) | error rate 0.0000 (0.0063 before ignoring spaces); "NOT fully paid" and the amounts survived | The scan was read perfectly for meaning |
| Hindi scan (OCR) | error rate 0.0130, but the reference number `OCR-2026-004` was damaged (`0(7९-2026-004`) | A low error rate can hide one wrong ID. A second English-only OCR pass repairs it (error rate 0.0000) |
| Hindi law page 2 | the built-in text of the PDF was rejected: 6.6% of Hindi words began with a vowel sign (should be about 0%), so OCR was used | Some PDFs look fine but contain wrong letters; the app notices |
| Duplicate / corrected copy | Hindi duplicate PDF: *identical upload* (same SHA-256 `99f550c80981...`). `response_v2.pdf`: *corrected copy* (91% similar text, 28 March changed to 30 March) | Duplicates are not stored twice; corrections become a new version and the old one is kept |

### 4.2 Searching the library (Task 2) - 10 public questions
| Method | Recall@5 | MRR@5 | Same, with a looser overlap rule (25%) |
|---|---|---|---|
| Keyword (BM25) | 0.600 | 0.453 | 0.800 / 0.600 |
| Meaning (embeddings) | 0.500 | 0.325 | 0.600 / 0.425 |
| Both together (Hybrid) | 0.600 | 0.417 | 0.800 / 0.553 |

*Recall@5* = how many of the right passages are in the top 5. *MRR@5* = how high the first right passage is (1.0 = first place).
For example on question Q05, keyword search and Hybrid put the right document first; the meaning search put it second.
**Graph** (links between Contract Act sections 70, 73, 74, 75 and judgments that mention them; 13 records chosen, 5 of them with links, 66 links in total, 35 of the mentions name the Act explicitly and 25 are inferred from the document):
for the three graph questions (Q01, Q03, Q09) the averages were the same with links off and on (Recall@5 1.000, MRR@5 0.611). Our safe rule (links may only fill places 4-5) changed nothing here;
a version where the graph competes equally with search was clearly worse (Q01 fell to 0.00/0.00 and Q03's MRR to 0.20), which is why the safe rule exists.

### 4.3 The reranker (Task 3)
- **Data:** 83 question-passage pairs, all checked by me. The AI drafted 87; I **dropped 4 and flipped the label of 5**. Pairs are in `data_checked/reranker_pairs.jsonl` (the exact number of hard negatives is in `artifacts/task3/dataset_report.json`).
- **Two versions, one difference:** *pointwise* (judge each passage alone) vs *pairwise* (learn "A should be above B" for the same question). Everything else is identical. This is the ablation.
- **Choice:** the held-out validation chose *pointwise*. Then both models were frozen and tested once on the ten public questions.

| Order of the top 20 | Recall@5 | MRR@5 | 25% rule |
|---|---|---|---|
| Hybrid as it came | 0.600 | 0.417 | 0.800 / 0.553 |
| Pointwise reranker | 0.500 | 0.420 | 0.800 / 0.620 |
| Pairwise reranker | 0.500 | 0.420 | 0.800 / 0.603 |

**Honest reading:** the rerankers did **not** improve Recall@5 (0.600 to 0.500) and MRR@5 moved by only 0.003. With so few training pairs and so few validation questions this is within noise.
For Q05 the right document was already first for all three (rank 1, 1, 1).

### 4.4 Review and meetings (Task 4)
- **Claim checker:** all 9 supplied claims were decided as expected (3 supported accepted, 0 of the 6 unsupported ones accepted; one claim cites another client's file and is blocked without opening it).
  The same sentence "INR 480,000 was paid on 28 March 2026" is *supported* with the original reply and *unsupported* with the corrected reply (it says 30 March).
  I also wrote 14 new differently-worded claims after building the rules: 13 were right at first, the miss was a safe "needs review" and I fixed the parser.
- **Petition's missing date** is stored as `state = "missing"`, `value = None`, `display = "missing"`, with the petition's own sentence "does not state the date" as evidence.
- **Meeting model** (DistilBERT, 12 roles, 337 test sentences):

| | macro-F1 | accuracy |
|---|---|---|
| Before training (random 12-way head) | 0.0115 | 0.0356 |
| After fine-tuning (learning rate 6e-5, best epoch 3) | **0.8264** | **0.8131** |

macro-F1 gives all 12 roles the same weight. Two learning rates (3e-5 and 6e-5) were compared on the dev set only (best dev macro-F1 0.8257 vs 0.8376).
Best roles: legal references 1.00, open questions 0.94, scheduled events 0.94, deadlines 0.94. Weakest: document status 0.55, other 0.61, facts 0.65.
- **Minutes for Client A:** an action with no owner is shown as "not stated (explicitly unassigned in the meeting)"; a missing deadline as "not stated (explicitly none agreed)";
  the table update that depends on bank papers keeps "after the bank material arrives" as a dependency.

### 4.5 Dependability and speed (Task 5)
- **22 of 22 scenario checks pass:** duplicate recognised; corrected reply gives **30 March 2026**; the old pinned link `vaidh://matter-a/matter-a-response@v1#p1:308-361` still shows **28 March 2026** plus "newer copy exists";
  Client B's invoice answer uses only B's files (INR 160,000 paid on 7 April 2026, nothing from A); B cannot read A's transcript, minutes or saved results; a damaged PDF gives `FILE_UNREADABLE` and a missing model gives `MODEL_UNAVAILABLE` with a limited, non-invented result.
- **One speed-up.** Slow step found by measuring: the "meaning" score of a question was computed three times per request. The change computes it once.
  Operation timed: *Hybrid top-20 search + reranker features, 10 public questions, full library, 50 requests per row, 1 process, CPU only.*

| Version | mean (ms) | median (ms) |
|---|---|---|
| A - before | 142.81 | 126.91 |
| B - after, new questions | 57.09 | 55.52 (2.29 times faster) |
| C - after, same question again (cache) | 11.99 | 8.12 (15.63 times faster) |

Results are identical (same rankings, same features, Recall@5 0.600, MRR@5 0.417). Memory: 112 MiB before the index, about 621 MiB after the runs; the cache itself uses 0.41 MiB; a client switch reuses nothing.
C is only a cache (it helps when the same question repeats); B is the real saving.

## 5. What is not perfect (unfinished work and known problems)

- **Minutes depend on predicted roles, and the model makes mistakes.** On Client A's meeting 29 of 45 sentences got the same role as the supplied labels. Examples: the two sentences giving the payment dates were called *deadlines* (with confidence 1.00);
  "We have not agreed to send a demand letter..." was called *other* (0.54), so that decision is missing from the minutes; some instruction sentences were called decisions or actions. The minutes list such doubts under `warnings`; a person must read them.
- **Meaning search was weaker than keyword search here.** The embedding model is a small general one, and legal questions share exact words and section numbers with their sources. Hybrid did not beat keyword search on MRR.
- **Passage scores are lower than document scores.** Some right passages are split across two chunks; each half fails the 50% overlap rule. That is why a 25% column is shown. Overlapping chunks would help but would change Task 1.
- **The reranker gave no gain** (section 4.3). It re-weights nine retrieval features and cannot read the text; it can never rescue a passage that is outside the top 20.
- **The graph gave no gain** in the final run (section 4.2).
- **OCR can hide a wrong ID** behind a low error rate; the repair only handles IDs shaped like `LETTERS-YEAR-NUMBER`.
- **The claim checker's rules were written after I saw the nine claims**, so 9/9 is optimistic; unusual wording becomes "needs review". Payment extraction assumes one payment per document, INR amounts and English sentences.
- **NER** (amounts, dates, laws, IDs, organisations) scored F1 1.0 on 63 entities I wrote by hand, but the rules were built on the same documents, so this is optimistic.
- **Client separation is software scoping, not security:** no login, no encryption. Anyone who can read the `store/` folder can read every client's files.
- **Client A's meeting contains no cancelled or revised decision,** so that code is tested on made-up transcripts only.
- **Peak memory** is not reported on Windows without `psutil`.

## 6. How to run it

### 6.1 What you need
- Python 3.11 (I used 3.11.9). Tested on Windows; written to work on Linux/macOS too.
- **Tesseract OCR with Hindi data**, on `PATH`. Windows: UB-Mannheim installer, tick "Hindi", check with `tesseract --list-langs` (must show `hin`). Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-hin`. macOS: `brew install tesseract tesseract-lang`.
- Internet **once** to download `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB), and `distilbert-base-uncased` (about 260 MB) only if you retrain the meeting model. No API key, no account.
- Hardware: a normal laptop is enough. A GPU is optional (I used a free Colab T4 only to train the meeting model, about 66 seconds per epoch, 11 epochs in total).

### 6.2 Install
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt       # optional: pip install psutil
$env:PYTHONUTF8=1                     # Windows: needed so JSON/Hindi text is read and written as UTF-8
```
If you see `UnicodeDecodeError ... 0x97`, run `python scripts/fix_encoding.py` once (it adds `encoding="utf-8"`, keeps `.bak` backups, safe to repeat), delete the affected file under `artifacts/` and rerun its script.

### 6.3 Put the data pack in place (not included in the ZIP)
Unzip it so that `Applied_AI_Student_Pack/data/...` sits next to this README, or set `$env:VAIDH_PACK="C:\path\to\Applied_AI_Student_Pack"` (Linux/macOS: `export VAIDH_PACK=...`).

### 6.4 Run everything, in this order
| Step | Command | Time on my laptop | Writes |
|---|---|---|---|
| Tests | `pytest -q tests` | about 2.5 minutes | - |
| Task 1 | `python scripts/task1_run.py`, then `python scripts/task1_ocr_identifiers.py` | short | `artifacts/task1/` |
| Task 2 (builds the indexes) | `python scripts/task2_eval.py` | indexes build in about 22 s (neural, first run downloads the model) | `artifacts/task2/` |
| Check the relevance pairs | `python scripts/task3_review.py` | manual: you read each pair | `data_checked/reranker_pairs.jsonl` |
| Train + freeze both rerankers | `python scripts/task3_train.py` | short | `artifacts/task3/models/` |
| Reranker test on public questions | `python scripts/task3_eval_public.py` | short | `artifacts/task3/results.md` |
| Meeting model | `python scripts/train_meeting.py` | about 12 min on a Colab T4 | `artifacts/meeting/` |
| Task 4 | `python scripts/task4_review.py`, then `python scripts/task4_minutes.py` | short | `artifacts/task4/` |
| Task 5 | `python scripts/task5_dependability.py`, then `python scripts/task5_measure.py --passes 5 --scaling` | short | `artifacts/task5/` |
| Facts for the written answers | `python scripts/answer_helpers.py all` | seconds | `artifacts/answer_facts.md` |
| Submission check | `python scripts/preflight_and_zip.py --run-tests` | about 3 minutes | - |

("short" = not timed separately, seconds to a couple of minutes each.)

### 6.5 Start the app
```powershell
streamlit run app.py
```
In the sidebar press **Load assignment demo files** (Client A: petition, reply v1, meeting. Client B: private note, response), then **Import corrected reply** to add `response_v2.pdf`.
`$env:VAIDH_DENSE="lsa"; streamlit run app.py` forces an offline stand-in for the meaning search; the app shows a warning when it is active, and none of the numbers above use it.

### 6.6 Reproduce the two rerankers, the ablation and the meeting model
- `python scripts/task3_train.py` trains **pointwise** and **pairwise**, picks the regularisation strength of each on held-out case families (validation MRR@5), retrains both on all checked pairs and freezes them:
  `artifacts/task3/models/reranker_pointwise.json`, `reranker_pairwise.json`, `FROZEN.json` (SHA-256 of both models and of the data).
  `task3_eval_public.py` refuses to run if a model or the data changed after freezing. To rerun the ablation, rerun these two commands.
- `python scripts/train_meeting.py` fine-tunes `distilbert-base-uncased` (smoke test: `--limit_meetings 6 --epochs 1 --lrs 5e-5 --out artifacts/meeting_smoke`).
  The trained weights are about 260 MB and are **not in the ZIP**; rebuild them with this command (about 12 minutes on a free Colab T4; scores may differ slightly between runs).
  Before/after scores, per-role precision/recall/F1, the training log and predictions are included in `artifacts/meeting/`.

### 6.7 Reset the demo
`python scripts/reset_demo.py` clears client folders, caches, diagnostics and the app workspace. It keeps the code, your checked pairs and the data pack. `--all` also deletes generated artifacts (it asks first).

## 7. Code map

| File | Purpose |
|---|---|
| `vaidh/pdfio.py`, `ner.py`, `ocrcheck.py` | text + OCR with word boxes, entity rules, ID check and repair after OCR |
| `vaidh/registry.py`, `corpus.py` | document identity and versions, exact-offset passages |
| `vaidh/search.py`, `answer.py`, `graph.py` | keyword / meaning / hybrid search, cited answers, law-section graph |
| `vaidh/rerank.py` | checked-pair validation (leakage guards), features, the two scorers |
| `vaidh/payments.py`, `claims.py` | payment fields and comparison, claim-vs-passage checker |
| `vaidh/meeting_data.py`, `meeting_model.py`, `minutes.py` | meeting input format, model loading, minutes rules |
| `vaidh/workspace.py`, `fastpath.py`, `sysinfo.py` | client scoping + cache + diagnostics, the speed-up, hardware/RAM helpers |
| `app.py` | the Streamlit app |
| `scripts/` | one script per task, plus `answer_helpers.py`, `preflight_and_zip.py`, `reset_demo.py`, `fix_encoding.py` |
| `tests/` | unit, scenario and headless UI tests |
| `docs/REPORT.pdf` | the two-page technical report |

## 8. Decisions and assumptions (the "why")

- **Rules before models where mistakes are costly.** Amounts, dates and IDs are found with simple rules so every match can be explained. Models are used only where rules cannot work (meeting roles, reranking).
- **Never guess.** Missing date -> "missing". Unclear claim -> "needs review". Question the library cannot answer -> "insufficient". No owner in the meeting -> "not stated".
- **Every value keeps its source** (document, page, character range, exact quote) so a person can check it.
- **Matching rule for Recall/MRR:** a retrieved passage counts if it is from the same document and text version and overlaps at least 50% of the shorter of the two passages. The 25% column is only a sensitivity check, not the headline.
- **Filters and missing data:** a filter on a field the record does not have excludes it; no filter never excludes (so a statute without a court is still found when no court is chosen). Filters are applied before ranking, so no method can bypass them.
- **Hybrid** = reciprocal rank fusion (k = 60) of keyword and meaning rankings, because their scores are on different scales. **Graph passages** may only fill places 4-5 and obey the same filters.
- **Corrected copy** = at least 85% similar text plus shared reference IDs inside one client folder. The first copy stays current until the user picks another; old copies and links remain.
- **Cache safety:** cache keys contain the client, the exact file bytes and (for minutes) the model hash, so a corrected file or another client can never receive an old answer.
- **No cheating on the public test:** public questions and their passages are never used for training; automatic guards in `vaidh/rerank.py` check this (train-split documents only, no 12-word overlap with any reference text, no look-alike questions, held-out families stay held out).
- Character offsets for client PDFs are counted in our own cleaned page text (NFKC, one newline between lines); offsets for the library are counted in the supplied text.

## 9. Reused libraries, models and AI help

Libraries: PyMuPDF, pytesseract + Tesseract, NumPy, SciPy, scikit-learn, sentence-transformers, transformers, PyTorch, Streamlit, pytest.
Pretrained models: `sentence-transformers/all-MiniLM-L6-v2` and `distilbert-base-uncased`. No external API is called.

**AI help.** I used an AI assistant (Claude, Anthropic) heavily. It wrote most of the code, the tests and the documentation, and drafted the first 87 relevance pairs.
I ran everything myself on my Windows laptop and on Google Colab. I read each drafted pair against its source passage (4 dropped, 5 flipped, 83 kept and marked as checked),
trained the meeting model on Colab, fixed a Windows text-encoding problem, and wrote down the numbers in this README from my own runs.
I studied the main modules (section 7) so that I can explain and reproduce the results. If new documents or questions are given in the interview, the frozen models and settings are used as they are; nothing is retrained.

## 10. Small glossary

- **OCR** - turning a picture of text (a scan) into real text. **CER** - character error rate of OCR (0 = perfect).
- **Embedding / "meaning search"** - turning text into numbers so similar meanings are close. **BM25 / "keyword search"** - ranking by shared words.
- **Hybrid / RRF** - combine two rankings by adding 1/(60 + rank) from each.
- **Reranker** - a small model that re-orders the first search results. **Hard negative** - a passage that looks relevant (shares words) but does not answer the question.
- **Pointwise vs pairwise** - training on single passages vs training on "A should rank above B" pairs.
- **macro-F1** - the average F1 score over all roles, each role counted equally. **Recall@5 / MRR@5** - see section 4.2.
- **Scope / client folder** - the selected client; everything private lives inside it.