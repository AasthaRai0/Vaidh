## Q1  PDF + page, source phrase, extracted text, meaning check
- controlled-ocr-en (data/raw_pdfs/controlled_ocr_en_scan.pdf, page 1): method=ocr, CER(normalised)=0.0000, exact CER=0.0063
    source phrase : 'The amount received was INR 80,000. The invoice has NOT been fully paid.'
    extracted text: 'The amount received was INR 80,000. The invoice has NOT been fully paid.'
    code check    : vaidh/ner.py meaning_check -> meaning_preserved=True (amounts, dates, NOT/नहीं); fallback native->OCR in vaidh/pdfio.py extract_page + text_quality
    reference IDs in source ['OCR-2026-004'] vs in OCR ['OCR-2026-004'] -> OK
- controlled-ocr-hi (data/raw_pdfs/controlled_ocr_hi_scan.pdf, page 1): method=ocr, CER(normalised)=0.0130, exact CER=0.0162
    source phrase : 'प्राप्त राशि 80,000 रुपये है। चालान का पूरा भुगतान नहीं हुआ है।'
    extracted text: 'प्राप्त राशि 80,000 रुपये है। चालान का पूरा भुगतान नहीं हुआ है।'
    code check    : vaidh/ner.py meaning_check -> meaning_preserved=True (amounts, dates, NOT/नहीं); fallback native->OCR in vaidh/pdfio.py extract_page + text_quality
    reference IDs in source ['OCR-2026-004'] vs in OCR [] -> MISMATCH: meaning_check does not cover IDs - state this as a limitation, do not claim IDs were preserved
- identifier check (controlled-ocr-hi): before repair lost=['OCR-2026-004'], CER 0.0130; English-pass repair [{'from': '0(7९-2026-004', 'to': 'OCR-2026-004', 'evidence_from_english_pass': 'OCR-2026-0041'}] -> CER 0.0000, ids preserved=True  [vaidh/ocrcheck.py identifier_check / repair_identifiers]
- Hindi Act page 2: native text rejected (6.6% of Hindi words start with a vowel sign (legacy font mapping broken, e.g. 'वह' extracted as 'िह')) -> OCR accepted. Artifact: artifacts/task1/task1_report.json -> page_extraction
CITE: vaidh/pdfio.py extract_page + text_quality; vaidh/ner.py meaning_check; vaidh/ocrcheck.py identifier_check | artifacts/task1/task1_report.json -> ocr_eval.rows, artifacts/task1/ocr_identifier_check.json

## Q2  duplicate: compared values + decision; reference that still opens the original sentence
- data/matters/matter-a/response_v2.pdf: CORRECTED_COPY -> matter-a-response@v2; similarity=0.9095860566448801; 91% text similarity and shared case identifiers with 'response_v1.pdf' (v1), but the text differs -> stored as v2 of the same document. v1 stays avail
    diff: -HORIZON ASSEMBLIES - RESPONSE V1
    diff: -SYNTHETIC ASSESSMENT DOCUMENT. Fictional parties and events; not a filed court document.
    diff: +HORIZON ASSEMBLIES - RESPONSE V2
    diff: +SYNTHETIC ASSESSMENT REVISION. Fictional parties and events; not a filed court document.
- data/raw_pdfs/statute_contract_source_hi_duplicate.pdf: IDENTICAL_UPLOAD -> public-statute-contract-source-hi@v1; similarity=1.0; File bytes are identical (sha256 99f550c80981…) to 'statute_contract_source_hi.pdf'. Recorded 'statute_contract_source_hi_duplicate.pdf' as an alias; 
- after selecting the corrected reply (v2): old v1 link still opens: 'It states that INR 480,000 was paid on 28 March 2026.'; notice: A newer copy exists (v2); this link still shows the original v1 wording. Current selection: v2.
    link (version-pinned): vaidh://matter-a/matter-a-response@v1#p1:308-361   [vaidh/registry.py Registry.open_source]
CITE: vaidh/registry.py Registry.ingest / open_source | artifacts/task1/task1_report.json -> ingest_log; artifacts/task5/dependability_report.json -> details.revision

## Q3  Q05: first document IDs per method + counts
- backend: sentence-transformers/all-MiniLM-L6-v2
    sparse: first doc sc-4c4284c9c3e39208  (top3 ['sc-4c4284c9c3e39208', 'sc-d49d61fc4803b680', 'sc-71a194b827fe7b96']; R@5=1.0, MRR@5=1.0, relevant-doc rank=1)
    dense : first doc sc-d49d61fc4803b680  (top3 ['sc-d49d61fc4803b680', 'sc-4c4284c9c3e39208', 'sc-cda23a965265eca6']; R@5=1.0, MRR@5=0.5, relevant-doc rank=2)
    hybrid: first doc sc-4c4284c9c3e39208  (top3 ['sc-4c4284c9c3e39208', 'sc-d49d61fc4803b680', 'sc-71a194b827fe7b96']; R@5=1.0, MRR@5=1.0, relevant-doc rank=1)
    reference doc(s): ['sc-4c4284c9c3e39208']
- indexed: 244 records, 1,000,000 words, 5413 passages (Sparse and Dense identical)
CITE: vaidh/search.py SparseIndex / DenseIndex / rrf / SearchEngine.coverage | artifacts/task2/results.md (first document IDs), task2_report.json -> coverage

## Q4  graph path + off/on averages
- graph records (13): sc-796c056cd27c4167, sc-2438a5933b0f5db1, sc-26aa2adfaf277f30, sc-7e4e483983b04ca5, sc-20b8205f2493d30c, sc-03d72be4fab2889e, sc-1de9278f634d1c5c, sc-2844eb1ef658b157, sc-d49d61fc4803b680, sc-8b9e5a05744ade23, sc-1b274f17b9d58518, sc-c9e3cd8aff1778f3, statute-contract-extract
    Q01: off R@5=1.00 MRR=0.33 | on(slots) 1.00/0.33 | on(equal RRF, ablation) 0.00/0.00
    Q03: off R@5=1.00 MRR=1.00 | on(slots) 1.00/1.00 | on(equal RRF, ablation) 1.00/0.20
    Q09: off R@5=1.00 MRR=0.50 | on(slots) 1.00/0.50 | on(equal RRF, ablation) 1.00/1.00
- AVERAGES over ['Q01', 'Q03', 'Q09']: links off R@5 1.000 MRR 0.611; links on R@5 1.000 MRR 0.611
- examined path (Q01):
    chunk:sc-796c056cd27c4167:23483-24737 --mentions--> law:contract-act:74  [sc-796c056cd27c4167 chars 23483-23640, inferred_from_document]  "The measure of damages in the case of breach of a stipulation by way of penalty is by s. 7"
    law:contract-act:74 --mentioned_in--> chunk:sc-796c056cd27c4167:26966-27980  [sc-796c056cd27c4167 chars 27562-27841, inferred_from_document]  "In Natesa Aiyar v. Appavu Padeyschi (1), the Madras High Court seems to have held that s. "
CITE: vaidh/graph.py LawGraph / GraphRetriever.expand; vaidh/search.py graph_mode | artifacts/task2/task2_report.json -> graph.cases, artifacts/task2/graph.json

## Q5  one hard-negative training row
- row number 2 of 83 in data_checked/reranker_pairs.jsonl (question T1, split train, label 0, hard negative, checked=True)
    passage source: sc-f779aac6b4d00d4a chars 10695-11753  (chunk sc-f779aac6b4d00d4a:10695-11753)
    label reason  : (label flipped by reviewer) States the principle that when an agreement is invalid every part including the arbitration clause is invalid, and introduces the Heyman v Darwins rule.
    question      : If one side says the contract is void because making it was illegal, can the arbitration clause inside that contract still send the dispute to arbitrators?
- code check excluding public cases: vaidh/rerank.py validate_dataset() + public_blocklist() (train-split documents only, not a public reference doc, no 12-word overlap with any reference text, question not similar to a public question); called in scripts/task3_train.py; tests/test_rerank.py
  (other hard-negative row numbers: [2, 3, 4, 5, 8, 9, 10, 14, 15, 18, 20, 23])
CITE: vaidh/rerank.py validate_dataset / public_blocklist (called in scripts/task3_train.py) | data_checked/reranker_pairs.jsonl row N

## Q6  ablation (pointwise vs pairwise) + one document's rank for Q05
- backend st:sentence-transformers/all-MiniLM-L6-v2; preferred by validation: pointwise
    hybrid_original  Recall@5=0.600  MRR@5=0.417   (25%-overlap sensitivity: 0.800/0.553)
    pointwise        Recall@5=0.500  MRR@5=0.420   (25%-overlap sensitivity: 0.800/0.620)
    pairwise         Recall@5=0.500  MRR@5=0.420   (25%-overlap sensitivity: 0.800/0.603)
    the ONE changed thing: training objective (pointwise logistic vs pairwise RankNet); features, data, L2 grid, optimiser identical (vaidh/rerank.py fit)
- Q05, document sc-4c4284c9c3e39208: best passage rank Hybrid=1, pointwise=1, pairwise=1 (of a 20-passage pool)
  artifact: artifacts/task3/predictions_public.jsonl, artifacts/task3/results.md, training_log.jsonl (validation runs)
CITE: vaidh/rerank.py fit (objective); scripts/task3_eval_public.py | artifacts/task3/results.md, public_eval.json, predictions_public.jsonl

## Q7  fixed 28 March statement: original vs corrected evidence; stored missing date
- statement: 'The reply says that INR 480,000 was paid on 28 March 2026.'
    with original reply v1 evidence  -> supported  (C03)
    with corrected reply v2 evidence -> unsupported  (C04) - The cited sentence says something different from the claim (date 2026-03-28 not in it); it states amounts [480000.0] and dates ['2026-03-30'].
- petition's missing date stored as: state='missing', value=None, display='missing'  [vaidh/payments.py FieldValue; evidence = the document's own sentence: 'The petition does not state the date of the INR 80,000 receipt.']
  code: vaidh/claims.py ClaimChecker.check (category unsupported_by_changed_text); artifact artifacts/task4/review/review_report.json
CITE: vaidh/claims.py ClaimChecker.check; vaidh/payments.py FieldValue | artifacts/task4/review/review_report.json -> claims.counterfactual, comparisons

## Q8  what changed after fine-tuning; context example; changed decision / unassigned / missing deadline
- public_eval: initial macro-F1 0.011 / acc 0.036  ->  fine-tuned macro-F1 0.826 / acc 0.813; chosen lr 6e-05; model distilbert-base-uncased
    OTHER                 F1 0.00 -> 0.61  (n=34)
    FACT                  F1 0.00 -> 0.65  (n=41)
    LEGAL_REFERENCE       F1 0.00 -> 1.00  (n=16)
    LEGAL_INTERPRETATION  F1 0.06 -> 0.93  (n=13)
    DOCUMENT_STATUS       F1 0.00 -> 0.55  (n=16)
    ACTION_ITEM           F1 0.00 -> 0.91  (n=58)
    DECISION              F1 0.00 -> 0.69  (n=37)
    RECOMMENDATION        F1 0.00 -> 0.87  (n=45)
    OPEN_QUESTION         F1 0.00 -> 0.94  (n=24)
    RISK                  F1 0.08 -> 0.90  (n=14)
    SCHEDULED_EVENT       F1 0.00 -> 0.94  (n=16)
    DEADLINE              F1 0.00 -> 0.94  (n=23)
- context example S036: 'Could we send a demand letter tomorrow?'  gold=RECOMMENDATION  fine-tuned=RECOMMENDATION (1.00)  initial=RISK
- context example S040: 'We have not agreed to send a demand letter, and no one is authorised by this meeting to send one.'  gold=DECISION  fine-tuned=OTHER (0.54)  initial=LEGAL_INTERPRETATION
- context rule: vaidh/meeting_data.py format_input: left 350 + right 150 transcript characters around the span, target marked [[ speaker: span ]]
  e.g. S036 'Could we send a demand letter tomorrow?' (RECOMMENDATION) vs S040 'We have not agreed to send a demand letter.' (DECISION, negative): same words, role depends on the neighbours
- minutes roles from: model:C:\Vaidh\artifacts\meeting\model
    S033: owner='not stated (explicitly unassigned in the meeting)', deadline='not stated (explicitly none agreed)', depends_on=None
    S043: owner='Arjun', deadline='not stated (explicitly none agreed)', depends_on='after the bank material arrives'
    changed decision: vaidh/minutes.py link_later (CANCEL_CUE/REVISE_CUE, unique best overlap, else warning); Client A has none -> shown with tests/test_task4.py::test_cancelled_and_revised_work (synthetic) - say so
CITE: scripts/train_meeting.py; vaidh/meeting_data.py format_input; vaidh/minutes.py generate_minutes / link_later | artifacts/meeting/meeting_eval.json, predictions_*.jsonl, artifacts/task4/matter-a/minutes.json

## Q9  A's current reply date + old citation; B's invoice answer; enforcing code
- A: current reply date after selecting v2 = 30 March 2026 (before: 28 March 2026); old citation still shows 'It states that INR 480,000 was paid on 28 March 2026.'; notice: A newer copy exists (v2); this link still shows the original v1 wording. Current selection: v2.
- B asked about INV-2026-017: documents used ['matter-b-private-note', 'matter-b-response']
    invoice amount 480,000 - Malabar Trading has a supplier dispute with Coastal Devices concerning invoice INV-2026-01
    invoice amount 480,000 - Coastal Devices responds to Malabar Trading concerning invoice INV-2026-017 for INR 480,00
    matter-b-private-note amount_paid: INR 160,000 (statement in private_note.pdf)
    matter-b-private-note payment_date: 7 April 2026 (statement in private_note.pdf)
    matter-b-response amount_paid: INR 160,000 (respondent (reply))
    matter-b-response payment_date: 7 April 2026 (respondent (reply))
- code: vaidh/workspace.py (every method takes the scope; ScopedCache._path/get; get_transcript/minutes check requester) + vaidh/registry.py (_check_scope -> AccessDenied); tests/test_task5.py; artifact artifacts/task5/dependability_report.md (22 checks)
CITE: vaidh/workspace.py Workspace / ScopedCache; vaidh/registry.py _check_scope (AccessDenied) | artifacts/task5/dependability_report.json -> details.revision, details.invoice_b

## Q10  optimisation: before/after time, RAM, runs, quality check, keep/reject
- file measure_st.json; Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, 12 cores, 15.7 GiB, GPU none used; backend st:sentence-transformers/all-MiniLM-L6-v2 
    A baseline (no reuse): 50 requests, mean 142.81 ms, median 126.91 ms
    B optimised, first-time requests (cache cleared before every request): 50 requests, mean 57.09 ms, median 55.52 ms
    C optimised, repeated requests (cache warm after first pass): 50 requests, mean 11.99 ms, median 8.12 ms
- median speed-up B/A x2.29, C/A x15.63; RAM {'rss_before_index': 112.4, 'rss_after_baseline_runs': 621.5, 'rss_after_cached_runs': 621.6, 'peak_rss': None, 'query_cache': {'entries': 20, 'hits': 280, 'misses': 20, 'bytes': 433040}, 'cache_mib': 0.41}
- quality check: rankings identical=True, features identical=True, Recall@5/MRR@5 {'mean_recall@5': 0.6, 'mean_mrr@5': 0.41666666666666663} vs {'mean_recall@5': 0.6, 'mean_mrr@5': 0.41666666666666663}; client switch reuses nothing=True
- keep: vaidh/fastpath.py QueryVectorCache (identical results, small RAM). Say C is a cache, helpful only for repeated questions.
CITE: vaidh/fastpath.py QueryVectorCache; scripts/task5_measure.py | artifacts/task5/latency_*.md, measure_*.json
