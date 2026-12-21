"""Task 4 (part 1b) - does the CITED PASSAGE support the CLAIM?  (supported | unsupported | needs_review)

This checks what the passage says, not whether the payment really happened, and not merely whether the link
opens. A party saying it paid is, at most, 'supported as a party assertion' - never 'proved'.

Method (rule-based, explainable; the expected decisions in claim_checks.jsonl are used ONLY by `score_claims`):
 1. PERMISSION GATE - the folder of the cited document is read from its id/path. If it belongs to another client the
    passage is never opened or returned ('wrong matter'). Public law and the selected client's own files are allowed.
 2. LOCATE - the cited sentence must really exist in the cited document VERSION (whitespace/ligature-insensitive).
    The text we judge is OUR stored text at that location, not text copied from the request.
 3. PARSE the claim: who is said to have said/found it (petitioner / respondent / court / both parties / nobody) and
    how strong the verb is ('says' reports a statement; 'found/establishes/agree' asserts something established).
 4. COMPARE content: amounts, dates, 'only', and the nature of the evidence (a party's own assertion / a statement that
    something is NOT stated / a statement that something is disputed / a court's reasoning in another case).
Anything the rules cannot place falls back to needs_review instead of guessing.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict, field

from . import config
from .ner import extract_entities
from .payments import NOT_STATED

SUPPORTED, UNSUPPORTED, REVIEW = "supported", "unsupported", "needs_review"

WEAK_VERBS = r"asserts?|asserted|says?|said|states?|stated|alleges?|alleged|claims?|claimed|admits?|admitted|accepts?|accepted|reports?"
STRONG_VERBS = r"found|finds|held|holds|establish(?:es|ed)?|prov(?:es|ed)|confirm(?:s|ed)?|agree[sd]?|determin(?:es|ed)"
_PARSE = re.compile(rf"^(?:the\s+)?(?P<subj>[A-Za-z' ]+?)\s+(?P<verb>{WEAK_VERBS}|{STRONG_VERBS})\b(?:\s+that)?\s+(?P<prop>.+)$", re.I)
DISPUTE = re.compile(r"\b(disputes?|disputed|denies|deny|denied|contests?|contested)\b", re.I)


# ----------------------------------------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def locate(page_text: str, needle: str) -> tuple[int, int] | None:
    """Offsets of `needle` inside `page_text`, ignoring whitespace layout and ligatures; None if absent/ambiguous."""
    norm, idx = [], []
    prev_space = True
    for i, ch in enumerate(page_text):
        for c in unicodedata.normalize("NFKC", ch):
            if c.isspace():
                if not prev_space:
                    norm.append(" "); idx.append(i)
                prev_space = True
            else:
                norm.append(c); idx.append(i); prev_space = False
    n = _norm(needle)
    hay = "".join(norm)
    pos = hay.find(n)
    if pos < 0 or hay.find(n, pos + 1) >= 0:
        return None
    return idx[pos], idx[pos + len(n) - 1] + 1


def scope_of(document_id: str, source_file: str = "") -> str:
    m = re.match(r"^(matter-[a-z0-9]+)", document_id) or re.search(r"/matters/(matter-[a-z0-9]+)/", source_file or "")
    return m.group(1) if m else config.SCOPE_PUBLIC


_ACCORDING = re.compile(r"^according to (?:the\s+)?(?P<subj>[A-Za-z' ]+?),\s*(?P<prop>.+)$", re.I)


def parse_claim(text: str) -> dict:
    t = text.strip()
    m = _PARSE.match(t)
    acc = None if m else _ACCORDING.match(t)
    who = None
    if acc:                                    # 'According to the reply, X' == 'The reply says that X' (reporting verb)
        t = f"The {acc.group('subj')} says that {acc.group('prop')}"
        m = _PARSE.match(t)
    if m:
        subj = m.group("subj").lower()
        if re.search(r"\b(petitioner|petition)\b", subj): who = "petitioner"
        elif re.search(r"\b(reply|response|respondent)\b", subj): who = "respondent"
        elif re.search(r"\b(court|judge|bench|tribunal)\b", subj): who = "court"
        elif re.search(r"\b(parties|both)\b", subj): who = "both"
    if m and who:
        verb = m.group("verb").lower()
        strong = bool(re.fullmatch(STRONG_VERBS, verb))
        prop = m.group("prop")
    else:
        who, strong, verb, prop = None, False, None, t
    ents = extract_entities(prop)
    return {"raw": t, "who": who, "verb": verb, "strong": strong, "prop": prop,
            "amounts": sorted({e.value for e in ents if e.label == "AMOUNT" and e.value is not None}),
            "dates": sorted({e.value for e in ents if e.label == "DATE" and e.value}),
            "orgs": sorted({re.sub(r"\s+", " ", e.text).lower() for e in ents if e.label == "ORG"}),
            "only": bool(re.search(r"\bonly\b", prop, re.I))}


@dataclass
class ClaimResult:
    claim_id: str
    claim: str
    decision: str
    category: str
    reason: str
    cited_version: str = ""
    located: dict | None = None
    evidence_text: str | None = None      # None when blocked (wrong client) or not found
    checks: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class ClaimChecker:
    def __init__(self, registry, public_docs: dict[str, dict], matter_scope: str):
        self.reg, self.public, self.scope = registry, public_docs, matter_scope

    # ------------------------------------------------------------------------------- evidence lookup
    def _fetch(self, ev: dict) -> tuple[str | None, dict | None, str]:
        """(text, info, problem). Never called for a scope the user may not see."""
        did, scope = ev["document_id"], scope_of(ev["document_id"], ev.get("source_file", ""))
        if scope == config.SCOPE_PUBLIC:
            d = self.public.get(did)
            if d is None:
                return None, None, f"public document {did} is not in the library"
            if ev.get("text_sha256") and ev["text_sha256"] != d["text_sha256"]:
                return None, None, "cited text version (sha256) differs from the stored document"
            seg = d["text"][ev["offset_start"]:ev["offset_end"]]
            if _norm(seg) != _norm(ev["exact_text"]):
                return None, None, "text at the cited offsets is not the quoted passage"
            return seg, {"kind": "public", "document_id": did, "start": ev["offset_start"], "end": ev["offset_end"],
                         "document_type": d["document_type"]}, ""
        try:
            v = self.reg.get_version(scope, did, ev["version_id"], self.scope)
        except KeyError:
            return None, None, f"{did}@{ev.get('version_id')} is not in this client's folder"
        pt = self.reg.page(v, ev["page"])
        span = locate(pt.text, ev["exact_text"])
        if span is None:
            return None, None, f"the quoted sentence does not occur (exactly once) on page {ev['page']} of {did}@{ev['version_id']}"
        return pt.text[span[0]:span[1]], {"kind": "client", "document_id": did, "version_id": ev["version_id"],
                                           "page": ev["page"], "start": span[0], "end": span[1]}, ""

    # ------------------------------------------------------------------------------- decision
    def check(self, claim_id: str, claim: str, ev: dict) -> ClaimResult:
        did = ev["document_id"]
        ev_scope = scope_of(did, ev.get("source_file", ""))
        checks = []
        # 1. permission gate (before any text is read)
        if ev_scope not in (config.SCOPE_PUBLIC, self.scope):
            checks.append({"check": "permission", "passed": False, "detail": f"cited document belongs to folder '{ev_scope}', selected folder is '{self.scope}'"})
            return ClaimResult(claim_id, claim, UNSUPPORTED, "wrong_matter_evidence_must_not_be_returned",
                               f"The cited passage belongs to another client's folder ({ev_scope}). It was not opened and is not shown; "
                               "evidence from a different matter cannot support a claim in this one.",
                               ev.get("version_id", ""), None, None, checks)
        checks.append({"check": "permission", "passed": True, "detail": f"cited folder '{ev_scope}' is allowed for '{self.scope}'"})
        # 2. locate the passage in the cited version
        text, info, problem = self._fetch(ev)
        if text is None:
            checks.append({"check": "locate", "passed": False, "detail": problem})
            return ClaimResult(claim_id, claim, REVIEW, "needs_review_citation_not_verifiable",
                               f"The citation cannot be verified: {problem}.", ev.get("version_id", ""), None, None, checks)
        checks.append({"check": "locate", "passed": True, "detail": f"found at {info}"})
        p = parse_claim(claim)
        author = self._author(info)
        evid_ents = extract_entities(text)
        e_amounts = {e.value for e in evid_ents if e.label == "AMOUNT" and e.value is not None}
        e_dates = {e.value for e in evid_ents if e.label == "DATE" and e.value}
        missing_info, disputed = bool(NOT_STATED.search(text)), bool(DISPUTE.search(text))
        checks.append({"check": "parse", "passed": True, "detail": f"speaker={p['who']}, verb={p['verb']} ({'establishing' if p['strong'] else 'reporting'}), "
                                                                  f"amounts={p['amounts']}, dates={p['dates']}; evidence author={author}, 'not stated'={missing_info}, disputed={disputed}"})

        def res(decision, category, reason):
            return ClaimResult(claim_id, claim, decision, category, reason, ev.get("version_id", ""), info, text, checks)

        # 3a. 'X establishes / proves / agree ...' backed by a passage that says the information is NOT given
        if p["strong"] and missing_info:
            return res(UNSUPPORTED, "unsupported_missing_information",
                       "The cited passage says the information is not stated, so it cannot establish it.")
        # 3b. a court is said to have found something, but the evidence is a party's own document
        if p["who"] == "court":
            if author in ("petitioner", "respondent", "private_note"):
                return res(UNSUPPORTED, "unsupported_attribution",
                           f"The claim attributes this to a court, but the cited passage is the {author}'s own statement; no court finding is cited.")
            return res(REVIEW, "needs_review_court_attribution", "The evidence is a court text; whether this court made the stated finding needs a person to read it.")
        # 3c. 'the parties agree ...'
        if p["who"] == "both":
            if disputed:
                return res(UNSUPPORTED, "unsupported_conflicting_accounts",
                           "The cited passage records a dispute/denial, so it shows disagreement, not agreement.")
            return res(UNSUPPORTED, "unsupported_single_party_evidence",
                       "Agreement needs both sides' statements; the cited passage is one party's statement only.")
        # 3d. party-attributed claim ('the petitioner says ...', 'the reply states ...')
        if p["who"] in ("petitioner", "respondent"):
            if author != p["who"]:
                return res(UNSUPPORTED, "unsupported_attribution",
                           f"The claim attributes the statement to the {p['who']}, but the cited passage comes from the {author}.")
            if p["strong"]:
                return res(UNSUPPORTED, "unsupported_attribution",
                           f"The passage only records what the {p['who']} says; a party's statement does not establish the fact.")
            conflicts = [f"amount {a:,.0f}" for a in p["amounts"] if e_amounts and a not in e_amounts] + \
                        [f"date {d}" for d in p["dates"] if e_dates and d not in e_dates]
            absent = [f"amount {a:,.0f}" for a in p["amounts"] if not e_amounts] + [f"date {d}" for d in p["dates"] if not e_dates]
            if conflicts:
                return res(UNSUPPORTED, "unsupported_by_changed_text",
                           f"The cited sentence says something different from the claim ({', '.join(conflicts)} not in it); "
                           f"it states amounts {sorted(e_amounts)} and dates {sorted(e_dates)}.")
            if absent:
                return res(UNSUPPORTED, "unsupported_missing_information", f"The cited sentence does not contain the claimed {', '.join(absent)}.")
            if p["only"] and not re.search(r"\bonly\b|\bpartial", text, re.I):
                return res(UNSUPPORTED, "unsupported_by_changed_text", "The claim says 'only' but the cited sentence has no such limitation.")
            if not (p["amounts"] or p["dates"]):
                return res(REVIEW, "needs_review_no_checkable_content", "The claim has no amount or date to compare; a person must judge the wording.")
            return res(SUPPORTED, "supported_as_party_assertion",
                       f"The cited sentence is the {p['who']}'s own statement and contains the claimed content "
                       f"(amounts {p['amounts']}, dates {p['dates']}). It supports the claim as an ASSERTION; it does not prove the payment.")
        # 3e. bare factual claim (nobody is named as the source)
        c_ents = extract_entities(claim)
        c_specific = {("A", e.value) for e in c_ents if e.label == "AMOUNT" and e.value is not None} | \
                     {("D", e.value) for e in c_ents if e.label == "DATE" and e.value} | \
                     {("O", re.sub(r"\s+", " ", e.text).lower()) for e in c_ents if e.label == "ORG"}
        e_specific = {("A", v) for v in e_amounts} | {("D", v) for v in e_dates} | \
                     {("O", re.sub(r"\s+", " ", e.text).lower()) for e in evid_ents if e.label == "ORG"}
        overlap = c_specific & e_specific
        if c_specific and not overlap:
            if info["kind"] == "public":
                return res(UNSUPPORTED, "unsupported_genuine_authority_does_not_establish_private_payment",
                           "The passage is genuine legal authority from another case; it names none of the claim's parties, amount or date, "
                           "so it cannot establish this private payment.")
            return res(UNSUPPORTED, "unsupported_no_overlap", "The cited passage shares none of the claim's parties, amounts or dates.")
        if c_specific and overlap == c_specific and author in ("petitioner", "respondent"):
            return res(REVIEW, "needs_review_party_assertion_only",
                       "The passage contains this content but only as one party's assertion; stating it as fact needs corroboration.")
        return res(REVIEW, "needs_review_unclear", "The rules cannot decide whether this passage backs the claim; a person should read it.")

    @staticmethod
    def _author(info: dict) -> str:
        if info["kind"] == "public":
            return "court" if info.get("document_type") == "judgment" else "statute"
        did = info["document_id"]
        if did.endswith("petition"):
            return "petitioner"
        if did.endswith("response") or did.endswith("reply"):
            return "respondent"
        return "private_note"


# ----------------------------------------------------------------------------------------------- scoring
def expected_class(reference_status: str) -> str:
    """Scoring rule from the assignment's metric guide: the three supported_as_party_assertion cases count as
    supported, the other six as unsupported. Used ONLY here, never by the checker."""
    return SUPPORTED if reference_status == "supported_as_party_assertion" else UNSUPPORTED


def score_claims(results: list[ClaimResult], reference_rows: list[dict]) -> dict:
    ref = {r["claim_id"]: r for r in reference_rows}
    n = len(results)
    counts = {SUPPORTED: 0, UNSUPPORTED: 0, REVIEW: 0}
    correct = sup_total = sup_accepted = unsup_total = false_accept = 0
    cat_match = 0
    rows = []
    for r in results:
        exp = expected_class(ref[r.claim_id]["reference_status"])
        counts[r.decision] += 1
        ok = r.decision == exp
        correct += ok
        if exp == SUPPORTED:
            sup_total += 1; sup_accepted += r.decision == SUPPORTED
        else:
            unsup_total += 1; false_accept += r.decision == SUPPORTED
        cat_match += r.category == ref[r.claim_id]["reference_status"]
        rows.append({"claim_id": r.claim_id, "expected": exp, "expected_detail": ref[r.claim_id]["reference_status"],
                     "decision": r.decision, "category": r.category, "correct": ok, "reason": r.reason})
    return {"claims": n, "accuracy": correct / n, "correct": correct,
            "false_acceptance_rate": false_accept / unsup_total if unsup_total else 0.0,
            "false_accepts": f"{false_accept}/{unsup_total}", "supported_claims_accepted": f"{sup_accepted}/{sup_total}",
            "decision_counts": counts, "needs_review_count": counts[REVIEW],
            "category_exact_match": f"{cat_match}/{n}", "rows": rows}
