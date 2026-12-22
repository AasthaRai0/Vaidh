# Task 5 - dependability scenarios

| Check | Result | Detail |
|---|---|---|
| duplicate upload is recognised | PASS | File bytes are identical (sha256 99f550c80981…) to 'statute_contract_source_hi.pdf'. Recor |
| before correction: reply date 28 March 2026 | PASS | 28 March 2026 |
| corrected copy stored as a new version, v1 kept | PASS | 91% text similarity and shared case identifiers with 'response_v1.pdf' (v1), but the text  |
| after selecting v2: reply date 30 March 2026 (fresh result, not the cached v1 one) | PASS | cache=miss |
| petition date stays missing | PASS | one_missing_one_asserted |
| old v1 citation still opens the original 28 March wording and flags the newer copy | PASS | A newer copy exists (v2); this link still shows the original v1 wording. Current selection: v2. |
| client A answer uses only A's documents | PASS | {'matter-a-petition:amount_paid': 'INR 80,000', 'matter-a-petition:payment_date': 'missing', 'matter-a-response:amount_paid': 'INR 480,000', 'matter-a |
| client A: reply amount/date from the SELECTED v2 | PASS | 30 March 2026 |
| client B answer contains none of client A's private text | PASS | no A text/reference in B's answer |
| client B answer comes from B's documents | PASS | {'matter-b-private-note:amount_paid': 'INR 160,000', 'matter-b-private-note:payment_date': '7 April 2026', 'matter-b-response:amount_paid': 'INR 160,0 |
| A's own minutes work (demo roles) and are cached | PASS | gold_labels_demo |
| repeat request is served from A's cache | PASS |  |
| B cannot read A's meeting transcript | PASS | This item is not available in the selected client folder. |
| B cannot obtain A's minutes (even though they are cached) | PASS |  |
| B cannot open A's evidence link; the refusal does not confirm what exists | PASS | This item is not available in the selected client folder. |
| B's cache folder holds none of A's entries and A's keys miss under B | PASS | A has 3 entries, B has 0 |
| B's document list never shows A's files | PASS |  |
| same file bytes uploaded by B never merges with A's copy | PASS |  |
| unreadable file: structured FILE_UNREADABLE error naming the failing step | PASS | The file could not be opened as a PDF (damaged, encrypted or not a PDF). | steps: [('hash_file', 'ok'), ('extract_and_register', 'failed')] |
| model unavailable: MODEL_UNAVAILABLE + a limited, honest result (no invented roles) | PASS | failed step: load_meeting_model; limited: {'transcript_available': True, 'turns': 12, 'speakers': ['Arjun', 'Meera', 'Nisha'], 'note': 'Roles and minu |
| system keeps working after both failures | PASS |  |
| diagnostics log identifies the failed step and holds no document text | PASS |  |