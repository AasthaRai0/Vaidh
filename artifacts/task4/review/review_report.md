# Payment comparison - Client A

## Petition vs reply v1  (original reply)

| Field | Petition (petitioner's assertion) | Reply (respondent's assertion) | Comparison |
|---|---|---|---|
| payment_status | partially paid | fully paid | conflicting_assertions_no_court_finding - FLAGGED |
| amount_paid | INR 80,000 | INR 480,000 | conflicting_assertions_no_court_finding - FLAGGED |
| payment_date | missing | 28 March 2026 | one_missing_one_asserted - FLAGGED |

_This is a party's statement in its own document, not a fact established by a court; it does not prove that a payment occurred._

## Petition vs reply v2  (current selection after the correction)

| Field | Petition (petitioner's assertion) | Reply (respondent's assertion) | Comparison |
|---|---|---|---|
| payment_status | partially paid | fully paid | conflicting_assertions_no_court_finding - FLAGGED |
| amount_paid | INR 80,000 | INR 480,000 | conflicting_assertions_no_court_finding - FLAGGED |
| payment_date | missing | 30 March 2026 | one_missing_one_asserted - FLAGGED |

_This is a party's statement in its own document, not a fact established by a court; it does not prove that a payment occurred._

## Claim checks (C01-C09)

| Claim | Decision | Expected | Correct | Reason |
|---|---|---|---|---|
| C01 | supported | supported | yes | The cited sentence is the petitioner's own statement and contains the claimed content (amounts [80000.0], dates []). It supports the claim a |
| C02 | unsupported | unsupported | yes | The claim attributes this to a court, but the cited passage is the petitioner's own statement; no court finding is cited. |
| C03 | supported | supported | yes | The cited sentence is the respondent's own statement and contains the claimed content (amounts [480000.0], dates ['2026-03-28']). It support |
| C04 | unsupported | unsupported | yes | The cited sentence says something different from the claim (date 2026-03-28 not in it); it states amounts [480000.0] and dates ['2026-03-30' |
| C05 | unsupported | unsupported | yes | The cited passage says the information is not stated, so it cannot establish it. |
| C06 | supported | supported | yes | The cited sentence is the respondent's own statement and contains the claimed content (amounts [480000.0], dates ['2026-03-30']). It support |
| C07 | unsupported | unsupported | yes | The cited passage belongs to another client's folder (matter-b). It was not opened and is not shown; evidence from a different matter cannot |
| C08 | unsupported | unsupported | yes | The cited passage records a dispute/denial, so it shows disagreement, not agreement. |
| C09 | unsupported | unsupported | yes | The passage is genuine legal authority from another case; it names none of the claim's parties, amount or date, so it cannot establish this  |

Accuracy 100.0% (9/9) | false acceptance 0.0% (0/6) | supported accepted 3/3 | counts {'supported': 3, 'unsupported': 6, 'needs_review': 0} | needs review: 0

**Counterfactual (C03 vs C04):** same statement, only the cited evidence changed: v1 sentence -> supported; corrected v2 sentence -> unsupported.

**Limitation:** the rules were written after reading these nine claims, so 9/9 is optimistic; the checker handles templated '<party> says/states that ...' wording and falls back to needs_review otherwise (see tests/test_task4.py for 14 extra claims).