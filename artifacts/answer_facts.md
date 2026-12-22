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
  !! could not read the facts for Q3: UnicodeDecodeError: 'utf-8' codec can't decode byte 0x97 in position 22558: invalid start byte
CITE: vaidh/search.py SparseIndex / DenseIndex / rrf / SearchEngine.coverage | artifacts/task2/results.md (first document IDs), task2_report.json -> coverage

## Q4  graph path + off/on averages
  !! could not read the facts for Q4: UnicodeDecodeError: 'utf-8' codec can't decode byte 0x97 in position 22558: invalid start byte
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
  !! could not read the facts for Q6: UnicodeDecodeError: 'utf-8' codec can't decode byte 0x97 in position 22558: invalid start byte
CITE: vaidh/rerank.py fit (objective); scripts/task3_eval_public.py | artifacts/task3/results.md, public_eval.json, predictions_public.jsonl

## Q7  fixed 28 March statement: original vs corrected evidence; stored missing date
- statement: 'The reply says that INR 480,000 was paid on 28 March 2026.'
    with original reply v1 evidence  -> supported  (C03)
    with corrected reply v2 evidence -> unsupported  (C04) - The cited sentence says something different from the claim (date 2026-03-28 not in it); it states amounts [480000.0] and dates ['2026-03-30'].
- petition's missing date stored as: state='missing', value=None, display='missing'  [vaidh/payments.py FieldValue; evidence = the document's own sentence: 'The petition does not state the date of the INR 80,000 receipt.']
  code: vaidh/claims.py ClaimChecker.check (category unsupported_by_changed_text); artifact artifacts/task4/review/review_report.json
CITE: vaidh/claims.py ClaimChecker.check; vaidh/payments.py FieldValue | artifacts/task4/review/review_report.json -> claims.counterfactual, comparisons

## Q8  what changed after fine-tuning; context example; changed decision / unassigned / missing deadline
  !! missing artifacts/meeting/meeting_eval.json - run: python scripts/train_meeting.py
- context rule: vaidh/meeting_data.py format_input: left 350 + right 150 transcript characters around the span, target marked [[ speaker: span ]]
  e.g. S036 'Could we send a demand letter tomorrow?' (RECOMMENDATION) vs S040 'We have not agreed to send a demand letter.' (DECISION, negative): same words, role depends on the neighbours
  !! missing artifacts/task4/matter-a/minutes.json - run: python scripts/task4_minutes.py
CITE: scripts/train_meeting.py; vaidh/meeting_data.py format_input; vaidh/minutes.py generate_minutes / link_later | artifacts/meeting/meeting_eval.json, predictions_*.jsonl, artifacts/task4/matter-a/minutes.json

## Q9  A's current reply date + old citation; B's invoice answer; enforcing code
  !! could not read the facts for Q9: UnicodeDecodeError: 'utf-8' codec can't decode byte 0x85 in position 148: invalid start byte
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
