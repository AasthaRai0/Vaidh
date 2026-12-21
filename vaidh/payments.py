"""Task 4 (part 1) - read payment status / amount received / date of that payment out of the SELECTED documents.

Nothing here knows any amount or date: values come from sentences found in the page text at run time.
(`data/references/review_example.json` is used only by tests/scripts to CHECK what this module extracted.)

How a field is found (all rules are about sentence *structure*, not about particular numbers):
  amount_paid   the sentence that says something was received / paid and contains an INR amount, ranked by how
                directly the amount is the object of 'received/paid'. Sentences about the invoice total, demands,
                'remaining', 'unpaid' or 'balance' are NOT candidates (a total is not a payment).
  payment_date  only a date inside THAT same sentence. A sentence saying the date is not stated => 'missing'.
                Invoice dates, due dates, certificate dates and dates from other documents are never borrowed.
  payment_status  partial_payment_asserted | full_payment_asserted | not_stated, from cue phrases; a cue that is
                negated ('denies that ... fully settled') does not count as the opposite status.
Every filled value keeps the sentence it came from (page + offsets), who said it, and the standing caveat that a
party's statement is an assertion, not a court finding.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

from .answer import split_sentences
from .ner import extract_entities
from .pdfio import PageText

PAID_VERB = re.compile(r"\b(received|receipt|paid|payment|remitted|credited)\b", re.I)
NOT_STATED = re.compile(r"\b(does|do|did) not (state|specify|mention|give|record|say)\b|\bnot (stated|specified|recorded|mentioned)\b|"
                        r"\bno date\b|\bdate (is|was) (missing|not)\b", re.I)
NON_PAYMENT_AMOUNT_CONTEXT = re.compile(r"\b(remain(s|ing)?|balance|outstanding|unpaid|due|demand(ed)?|claim(s|ed)?|"
                                        r"invoice (is|was) for|total|invoice total|seeks?|requests?)\b", re.I)
PARTIAL_CUE = re.compile(r"\bonly\b|\bpartial(ly)?\b|\bpart[- ]payment\b|\bremain(s|ing)?\b[^.]*\bunpaid\b|\bunpaid\b", re.I)
FULL_CUE = re.compile(r"\b(in full|fully (paid|settled|discharged)|full (and final )?payment|completed in full|paid in full)\b", re.I)
NEGATION_BEFORE = re.compile(r"\b(not|no|never|denies|deny|disputes?|disputed|without|fails? to)\b[^.]{0,45}$", re.I)
SPEAKER = re.compile(r"\bthe (petitioner|respondent|claimant|appellant|defendant|plaintiff)\b", re.I)
NO_FINDING = re.compile(r"assertions?\b[^.]*\bno court finding|no court finding", re.I)

ASSERTION_CAVEAT = ("This is a party's statement in its own document, not a fact established by a court; "
                    "it does not prove that a payment occurred.")


@dataclass
class Evidence:
    page: int
    start: int          # offsets into the page's canonical text (see pdfio.PageText)
    end: int
    text: str


@dataclass
class FieldValue:
    field: str                       # payment_status | amount_paid | payment_date
    state: str                       # asserted | missing
    value: str | float | None        # normalised (status label, rupees, ISO date); None when missing
    display: str                     # what the table shows ('missing' for a missing field)
    evidence: Evidence | None
    stated_by: str                   # e.g. 'petitioner (petition)' - who made the statement
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DocPayment:
    role: str                        # 'petition' | 'reply'
    document_id: str
    version_id: str
    fields: dict[str, FieldValue] = field(default_factory=dict)
    caveat: str = ASSERTION_CAVEAT
    notice_sentence: Evidence | None = None   # the document's own 'these are assertions; no court finding' sentence
    sentences_considered: int = 0


def _sentences(pages: list[PageText]):
    for p in pages:
        for a, b in split_sentences(p.text):
            s = p.text[a:b]
            if len(s.split()) >= 3:      # drop paragraph labels such as 'P2.'
                yield p.page, a, b, s


def _party(pages: list[PageText], role: str) -> str:
    text = " ".join(p.text for p in pages)
    m = SPEAKER.search(text)
    if m:
        return m.group(1).lower()
    return "petitioner" if role == "petition" else "respondent"


def _amount_entities(sentence: str):
    return [e for e in extract_entities(sentence) if e.label == "AMOUNT" and e.value is not None]


def _score_amount_sentence(s: str, amt) -> float:
    """How strongly `amt` in sentence `s` is the amount RECEIVED / PAID (higher = better, <=0 = reject)."""
    if NOT_STATED.search(s):
        return 0.0
    before = s[max(0, amt.start - 30): amt.start]
    after = s[amt.end: amt.end + 40]
    if re.search(r"(remain(s|ing)?|balance|outstanding|unpaid|due|demand(ed)?|total)\W*(of|is|was|:)?\W*$", before, re.I):
        return 0.0
    if re.match(r"\W*(remain|is unpaid|was unpaid|is outstanding|is due)", after, re.I):
        return 0.0
    sc = 0.0
    if re.search(r"\b(received|paid|remitted|credited)\b[^.]{0,40}$", before, re.I):
        sc += 3.0                                   # '... has received only INR X'
    if re.match(r"\W*(was|were|has been|have been|is)\s+(paid|received|remitted|credited)\b", after, re.I):
        sc += 3.0                                   # 'INR X was paid'
    if re.search(r"\bpayment of\W*$", before, re.I):
        sc += 2.0
    if sc and re.search(r"\binvoice (is|was) for\b", before, re.I):
        sc -= 2.0
    return sc


def extract_document_payment(pages: list[PageText], role: str, document_id: str, version_id: str) -> DocPayment:
    out = DocPayment(role, document_id, version_id)
    party = _party(pages, role)
    stated_by = f"{party} ({role})"
    sents = list(_sentences(pages))
    out.sentences_considered = len(sents)

    # ---- who disclaims what: the document's own 'assertions, no court finding' sentence
    for pg, a, b, s in sents:
        if NO_FINDING.search(s):
            out.notice_sentence = Evidence(pg, a, b, s); break

    # ---- amount received / paid
    best = None
    for pg, a, b, s in sents:
        if not PAID_VERB.search(s):
            continue
        for amt in _amount_entities(s):
            sc = _score_amount_sentence(s, amt)
            if sc > 0 and (best is None or sc > best[0]):
                best = (sc, pg, a, b, s, amt)
    if best:
        _, pg, a, b, s, amt = best
        ev = Evidence(pg, a, b, s)
        out.fields["amount_paid"] = FieldValue("amount_paid", "asserted", amt.value, f"INR {amt.value:,.0f}", ev, stated_by,
                                               f"{amt.text} appears as the amount received/paid in this sentence")
        paid_sentence = best
    else:
        out.fields["amount_paid"] = FieldValue("amount_paid", "missing", None, "missing", None, stated_by,
                                               "no sentence states an amount as received/paid")
        paid_sentence = None

    # ---- date of that payment: ONLY inside the payment sentence, or an explicit 'date not stated' sentence
    date_field = None
    if paid_sentence:
        _, pg, a, b, s, amt = paid_sentence
        dates = [e for e in extract_entities(s) if e.label == "DATE" and e.value]
        if dates:
            d = dates[0]
            date_field = FieldValue("payment_date", "asserted", d.value, d.text, Evidence(pg, a, b, s), stated_by,
                                    "date taken from the same sentence as the amount paid")
    if date_field is None:
        miss = next(((pg, a, b, s) for pg, a, b, s in sents if NOT_STATED.search(s) and re.search(r"\bdate\b", s, re.I)), None)
        ev = Evidence(*miss) if miss else None
        date_field = FieldValue("payment_date", "missing", None, "missing", ev, stated_by,
                                "the document itself says the date is not stated" if miss else
                                "no date appears in the payment sentence; no other date is borrowed")
    out.fields["payment_date"] = date_field

    # ---- payment status (partial / full), negation-aware
    partial = full = None
    denied_full = None
    for pg, a, b, s in sents:
        if not PAID_VERB.search(s) and not FULL_CUE.search(s) and not re.search(r"\bsettled\b", s, re.I):
            continue
        if NOT_STATED.search(s):
            continue
        for m in FULL_CUE.finditer(s):
            if NEGATION_BEFORE.search(s[: m.start()]):
                denied_full = denied_full or Evidence(pg, a, b, s)
            elif full is None:
                full = Evidence(pg, a, b, s)
        if partial is None and PARTIAL_CUE.search(s) and (_amount_entities(s) or PAID_VERB.search(s)):
            if re.search(r"\b(received|paid|payment)\b", s, re.I) and re.search(r"\bonly\b|\bpartial", s, re.I):
                partial = Evidence(pg, a, b, s)
    if partial and not full:
        out.fields["payment_status"] = FieldValue("payment_status", "asserted", "partial_payment_asserted", "partially paid", partial, stated_by,
                                                  "sentence says only part was received" + ("; the document also denies full settlement" if denied_full else ""))
    elif full and not partial:
        out.fields["payment_status"] = FieldValue("payment_status", "asserted", "full_payment_asserted", "fully paid", full, stated_by,
                                                  "sentence says payment was completed in full")
    elif full and partial:
        out.fields["payment_status"] = FieldValue("payment_status", "asserted", "unclear_conflicting_within_document", "unclear (needs review)", full, stated_by,
                                                  "the document contains both partial and full-payment statements")
    else:
        out.fields["payment_status"] = FieldValue("payment_status", "missing", None, "not stated", denied_full, stated_by,
                                                  "no non-negated partial/full payment statement found")
    return out


# ---------------------------------------------------------------------------------------------- comparison
@dataclass
class ComparisonRow:
    field: str
    left: FieldValue
    right: FieldValue
    comparison: str       # agree | conflicting_assertions_no_court_finding | one_missing_one_asserted | both_missing
    flagged: bool
    explanation: str


def compare_documents(left: DocPayment, right: DocPayment) -> list[ComparisonRow]:
    rows = []
    for f in ("payment_status", "amount_paid", "payment_date"):
        a, b = left.fields[f], right.fields[f]
        if a.state == "missing" and b.state == "missing":
            cmp_, flag, why = "both_missing", True, "neither document states this value"
        elif a.state == "missing" or b.state == "missing":
            who = left.role if a.state == "missing" else right.role
            cmp_, flag, why = "one_missing_one_asserted", True, f"the {who} does not state it - shown as 'missing', not filled from the other document or from other dates"
        elif a.value == b.value:
            cmp_, flag, why = "agree", False, "both documents assert the same value (still assertions, not findings)"
        else:
            cmp_, flag, why = "conflicting_assertions_no_court_finding", True, "the two documents assert different values; no court finding resolves this"
        rows.append(ComparisonRow(f, a, b, cmp_, flag, why))
    return rows


# ---------------------------------------------------------------------------------------------- evidence opening
def evidence_ref(registry, scope: str, document_id: str, version_id: str, ev: Evidence) -> str:
    v = registry.get_version(scope, document_id, version_id, scope)
    return registry.make_ref(v, ev.page, ev.start, ev.end).uri()
