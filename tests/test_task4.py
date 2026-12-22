import json
import tempfile
from pathlib import Path

import pytest

from vaidh import config
from vaidh.claims import ClaimChecker, parse_claim, score_claims
from vaidh.corpus import load_documents
from vaidh.minutes import generate_minutes, render_markdown
from vaidh.payments import compare_documents, extract_document_payment
from vaidh.pdfio import PageText
from vaidh.registry import Registry

pytestmark = pytest.mark.skipif(not config.DATA.exists(), reason="set VAIDH_PACK to the student pack")
A, B = config.MATTER_A, config.MATTER_B
M = config.DATA / "matters"


@pytest.fixture(scope="module")
def reg():
    r = Registry(Path(tempfile.mkdtemp()))
    for f in ("petition", "response_v1", "response_v2"):
        r.ingest(M / "matter-a" / f"{f}.pdf", A)
    r.ingest(M / "matter-b/private_note.pdf", B)
    r.ingest(M / "matter-b/response.pdf", B)
    return r


def doc_payment(reg, did, vid, role, scope=A):
    v = reg.get_version(scope, did, vid, scope)
    return extract_document_payment([reg.page(v, p) for p in v.pages_processed], role, did, vid)


# ------------------------------------------------------------------------------------------ payments
def test_extracted_values_match_the_reference_only_for_checking(reg):
    ref = json.load(open(config.DATA / "references/review_example.json"))
    pet = doc_payment(reg, "matter-a-petition", "v1", "petition")
    rep = doc_payment(reg, "matter-a-response", "v1", "reply")
    for f in ref["fields"]:
        for doc, key in ((pet, "petition"), (rep, "response_v1")):
            want = f[key]["value"]
            got = doc.fields[f["field"]]
            assert (got.value if got.state == "asserted" else None) == want
            ev = got.evidence
            assert ev is not None and " ".join(ev.text.split()) == " ".join(f[key]["evidence"]["exact_text"].split())


def test_petition_date_is_missing_and_never_borrowed(reg):
    pet = doc_payment(reg, "matter-a-petition", "v1", "petition")
    d = pet.fields["payment_date"]
    assert d.state == "missing" and d.display == "missing" and d.value is None
    assert "does not state the date" in " ".join(d.evidence.text.split())     # the document's own statement is the evidence


def test_selecting_v2_changes_the_reply_date_only(reg):
    pet = doc_payment(reg, "matter-a-petition", "v1", "petition")
    r1 = compare_documents(pet, doc_payment(reg, "matter-a-response", "v1", "reply"))
    r2 = compare_documents(pet, doc_payment(reg, "matter-a-response", "v2", "reply"))
    assert r1[2].right.value == "2026-03-28" and r2[2].right.value == "2026-03-30"
    assert r2[2].left.state == "missing" and r2[2].comparison == "one_missing_one_asserted"
    assert [r.comparison for r in r2[:2]] == ["conflicting_assertions_no_court_finding"] * 2 and all(r.flagged for r in r2)


def _pt(text):
    return PageText("synthetic.pdf", 1, "native", "en", text)


def test_extraction_is_dynamic_not_hardcoded():
    """Different numbers/dates/wording must give different results - nothing is baked in."""
    txt = ("Invoice X-1 is for INR 900,000. The invoice was issued on 1 January 2025 and payment was due on 1 February 2025.\n"
           "The claimant says it has received only INR 125,000 on 3 June 2025. It says INR 775,000 remains unpaid.\n"
           "It denies that the invoice was fully settled.")
    d = extract_document_payment([_pt(txt)], "petition", "d", "v1")
    assert d.fields["amount_paid"].value == 125000
    assert d.fields["payment_date"].value == "2025-06-03"
    assert d.fields["payment_status"].value == "partial_payment_asserted"


def test_total_demand_and_other_dates_are_not_payment_fields():
    txt = ("The invoice total is INR 500,000. It was due on 1 March 2026.\n"
           "The claimant says INR 100,000 remains unpaid and a certificate dated 9 April 2026 was signed.\n"
           "The claimant says it has received only INR 50,000. The petition does not state the date of the receipt.")
    d = extract_document_payment([_pt(txt)], "petition", "d", "v1")
    assert d.fields["amount_paid"].value == 50000
    assert d.fields["payment_date"].state == "missing"          # 1 March / 9 April must not be borrowed


def test_negated_full_payment_is_not_full_payment():
    d = extract_document_payment([_pt("The petitioner denies that the invoice was fully settled. It disputes payment.")], "petition", "d", "v1")
    assert d.fields["payment_status"].value != "full_payment_asserted"


def test_no_payment_sentence_gives_missing_not_a_guess():
    d = extract_document_payment([_pt("The parties met on 5 May 2026 to discuss the weather and the invoice.")], "reply", "d", "v1")
    assert all(f.state == "missing" for f in d.fields.values())


# ------------------------------------------------------------------------------------------ claims
@pytest.fixture(scope="module")
def checker(reg):
    return ClaimChecker(reg, {d["document_id"]: d for d in load_documents()}, A)


def test_nine_supplied_claims(checker):
    rows = [json.loads(l) for l in open(config.DATA / "references/claim_checks.jsonl", encoding="utf-8")]
    res = [checker.check(r["claim_id"], r["claim"], r["cited_evidence"]) for r in rows]
    s = score_claims(res, rows)
    assert s["false_accepts"].startswith("0/") and s["supported_claims_accepted"] == "3/3"
    assert s["claims"] == 9 and s["accuracy"] >= 8 / 9
    c07 = next(r for r in res if r.claim_id == "C07")
    assert c07.decision == "unsupported" and c07.evidence_text is None and "Malabar" not in c07.reason and "160,000" not in c07.reason


def test_counterfactual_changes_only_the_evidence(checker):
    rows = {json.loads(l)["claim_id"]: json.loads(l) for l in open(config.DATA / "references/claim_checks.jsonl", encoding="utf-8")}
    c3, c4 = rows["C03"], rows["C04"]
    assert c3["claim"] == c4["claim"]
    r3 = checker.check("C03", c3["claim"], c3["cited_evidence"]); r4 = checker.check("C04", c4["claim"], c4["cited_evidence"])
    assert (r3.decision, r4.decision) == ("supported", "unsupported") and r4.category == "unsupported_by_changed_text"


def ev(doc, ver, text):
    return {"document_id": doc, "version_id": ver, "page": 1, "exact_text": text, "source_file": f"x/{doc}.pdf"}


PET = ev("matter-a-petition", "v1", "The petitioner says it has received only INR 80,000.")
P1 = ev("matter-a-petition", "v1", "Invoice INV-2026-017 is for INR 480,000.")
P3 = ev("matter-a-petition", "v1", "It disputes that the certificate was voluntary and denies that the invoice was fully settled.")
V1 = ev("matter-a-response", "v1", "It states that INR 480,000 was paid on 28 March 2026.")
V2 = ev("matter-a-response", "v2", "It states that INR 480,000 was paid on 30 March 2026.")
FULL = ev("matter-a-response", "v1", "The respondent says payment was completed in full.")
ADV = [  # claims I wrote AFTER building the rules (not in claim_checks.jsonl)
    ("The respondent alleges that INR 480,000 was paid on 30 March 2026.", V2, "supported"),
    ("The respondent claims INR 400,000 was paid on 30 March 2026.", V2, "unsupported"),
    ("The petitioner says INR 80,000 was received on 15 March 2026.", PET, "unsupported"),
    ("The reply establishes that payment was made in full.", FULL, "unsupported"),
    ("The respondent says INR 480,000 was paid.", PET, "unsupported"),
    ("The petitioner states that only INR 80,000 was received.", V1, "unsupported"),
    ("Both parties agree that INR 480,000 is the invoice total.", P1, "unsupported"),
    ("The petitioner says the certificate was not voluntary.", P3, "needs_review"),
    ("According to the reply, INR 480,000 was paid on 28 March 2026.", V1, "supported"),
    ("The respondent says INR 480,000 was paid on 28 March 2026.", V2, "unsupported"),
    ("The petitioner asserts that INR 480,000 was received.", PET, "unsupported"),
    ("The petition proves that INR 80,000 was received.", PET, "unsupported"),
    ("The court held that INR 480,000 was paid on 28 March 2026.", V1, "unsupported"),
    ("The petitioner says it received INR 80,000.", PET, "supported"),
]


@pytest.mark.parametrize("claim,evidence,expected", ADV)
def test_paraphrased_and_adversarial_claims(checker, claim, evidence, expected):
    assert checker.check("t", claim, evidence).decision == expected


def test_never_accepts_claim_when_cited_text_is_not_in_the_cited_version(checker):
    bad = ev("matter-a-response", "v2", "It states that INR 480,000 was paid on 28 March 2026.")   # v2 says 30 March
    r = checker.check("t", "The respondent says INR 480,000 was paid on 28 March 2026.", bad)
    assert r.decision == "needs_review" and r.category == "needs_review_citation_not_verifiable"


def test_client_switch_blocks_other_clients_evidence(reg):
    b = ClaimChecker(reg, {}, B)
    r = b.check("t", "The petitioner says it has received only INR 80,000.", PET)
    assert r.decision == "unsupported" and r.evidence_text is None and r.category == "wrong_matter_evidence_must_not_be_returned"
    a = ClaimChecker(reg, {}, A)
    note = ev("matter-b-private-note", "v1", "Malabar Trading's note says INR 160,000 was paid on 7 April 2026 and INR 320,000 remains unpaid.")
    assert a.check("t", "Matter A's bank payment was INR 160,000.", note).evidence_text is None


def test_parse_claim_roles():
    assert parse_claim("The court found that X.")["who"] == "court"
    assert parse_claim("The reply says that INR 5 was paid.")["strong"] is False
    assert parse_claim("Horizon paid Aster INR 480,000 on 28 March 2026.")["who"] is None


# ------------------------------------------------------------------------------------------ minutes
def _client_a():
    rows = [json.loads(l) for l in open(config.DATA / "meetings/public_eval.jsonl")]
    r = next(x for x in rows if x["source_file"].endswith("client_a_meeting.txt"))
    return r, (config.PACK / r["source_file"]).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def minutes_a():
    r, tr = _client_a()   # gold labels stand in for model predictions in this TEST ONLY
    return generate_minutes("matter-a-meeting", A, tr, [{**s, "role": s["label"]} for s in r["spans"]], "gold_labels_demo")


def by_span(items, sid):
    return next(i for i in items if i["source"]["span_id"] == sid)


def test_owners_and_deadlines_only_when_stated(minutes_a):
    acts = minutes_a["actions"]
    assert by_span(acts, "S017")["owner"] == "Meera" and by_span(acts, "S017")["deadline"]["iso"] == "2026-04-10"
    assert by_span(acts, "S026")["owner"] == "Arjun" and by_span(acts, "S026")["deadline"]["iso"] == "2026-04-11"
    s33 = by_span(acts, "S033")
    assert s33["owner"] == "not stated" and "unassigned" in s33["owner_display"] and "none agreed" in s33["deadline_display"]
    s43 = by_span(acts, "S043")
    assert s43["owner"] == "Arjun" and s43["deadline"] is None and "none agreed" in s43["deadline_display"] and "bank material" in s43["depends_on"]
    assert by_span(acts, "S015")["owner"].startswith("team")          # 'we' is not an individual
    assert by_span(acts, "S019")["condition"]                         # conditional action stays conditional
    assert by_span(acts, "S026")["accepted"] and by_span(acts, "S028")["accepted"]


def test_tentative_and_negative_items_do_not_become_tasks(minutes_a):
    texts = " ".join(a["text"].lower() for a in minutes_a["actions"])
    assert "demand letter" not in texts                                # Meera's suggestion and the 'not agreed' decision
    prop = next(p for p in minutes_a["proposals"] if "demand letter" in p["text"])
    assert prop["disposition"] == "not adopted" and prop["decided_in"]["span_id"] == "S040"
    neg = by_span(minutes_a["decisions"], "S040")
    assert neg["polarity"].startswith("negative")
    assert [c["source"]["span_id"] for c in minutes_a["commitments_not_to_do"]] == ["S020"]     # 'I will not replace...'


def test_dates_in_facts_are_not_deadlines(minutes_a):
    kinds = {(d["iso"], d["kind"]) for d in minutes_a["dates"]}
    assert ("2026-03-28", "date_mentioned_in_discussion") in kinds and ("2026-03-30", "date_mentioned_in_discussion") in kinds
    assert {d["iso"] for d in minutes_a["dates"] if d["kind"] == "deadline"} == {"2026-04-10", "2026-04-11"}


def test_required_documents_and_every_item_links_to_the_transcript(minutes_a):
    docs = {d["document"] for d in minutes_a["required_documents"]}
    assert {"bank statement entries", "payment advice"} <= docs and any("no-dues certificate" in d for d in docs)
    _, tr = _client_a()
    def walk(o):
        if isinstance(o, dict):
            if {"start", "end", "quote", "span_id"} <= o.keys():
                assert tr[o["start"]:o["end"]] == o["quote"]
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(minutes_a)
    assert "DEMO ONLY" in render_markdown(minutes_a)


def _synthetic(turns):
    """turns = [(speaker, [(role, text), ...]), ...] -> transcript, spans"""
    tr, spans, n = "Meeting date: 1 May 2026. Speakers: Ana (lawyer), Ben (researcher).\n\n", [], 0
    for ti, (spk, items) in enumerate(turns, 1):
        tr += f"[M{ti:02d}] {spk}: "
        for role, text in items:
            start = len(tr); tr += text + " "; n += 1
            spans.append({"span_id": f"S{n:03d}", "turn_id": f"M{ti:02d}", "speaker": spk, "text": text, "offset_start": start,
                          "offset_end": start + len(text), "role": role})
        tr += "\n\n"
    return tr, spans


def test_cancelled_and_revised_work():
    tr, sp = _synthetic([
        ("Ana", [("ACTION_ITEM", "I will send the draft to the court"), ("DEADLINE", "by 5 May 2026.")]),
        ("Ben", [("ACTION_ITEM", "I will file the petition"), ("DEADLINE", "by 10 May 2026.")]),
        ("Ana", [("DECISION", "Decision: we cancel the draft for the court and no longer need to send it.")]),
        ("Ben", [("DECISION", "Decision: the petition filing is moved to 20 May 2026.")]),
    ])
    m = generate_minutes("syn", A, tr, sp, "test")
    a1, a2 = m["actions"][0], m["actions"][1]
    assert a1["status"] == "cancelled" and a1["superseded_by"]["span_id"] == "S005"
    assert a2["status"] == "revised" and a2["revised_deadline"]["iso"] == "2026-05-20" and a2["revised_deadline"]["previous"] == "2026-05-10"
    assert a2["deadline"]["iso"] == "2026-05-10"                      # the original stays visible, not overwritten
    assert "CANCELLED" in render_markdown(m)


def test_ambiguous_revision_is_not_linked_but_warned():
    tr, sp = _synthetic([
        ("Ana", [("ACTION_ITEM", "I will draft the notice for the tenant.")]),
        ("Ben", [("ACTION_ITEM", "I will draft the notice for the landlord.")]),
        ("Ana", [("DECISION", "Decision: the notice drafting is postponed.")]),
    ])
    m = generate_minutes("syn", A, tr, sp, "test")
    assert all(a["status"] == "pending" for a in m["actions"])
    assert any("several earlier items" in w["warning"] for w in m["warnings"])


def test_unassigned_action_never_defaults_to_the_chair():
    tr, sp = _synthetic([("Ana", [("ACTION_ITEM", "Someone needs to request the signed lease."), ("OTHER", "No one has been assigned yet.")])])
    a = generate_minutes("syn", A, tr, sp, "test")["actions"][0]
    assert a["owner"] == "not stated" and a["owner_display"].startswith("not stated")


def test_role_warnings_and_bad_offsets():
    tr, sp = _synthetic([("Ana", [("OTHER", "Decision: we will pay."), ("FACT", "It happened.")])])
    sp[1]["confidence"] = 0.3
    m = generate_minutes("syn", A, tr, sp, "test")
    assert any("starts with 'Decision:'" in w["warning"] for w in m["warnings"]) and any("low role confidence" in w["warning"] for w in m["warnings"])
    sp[0]["offset_start"] += 1
    with pytest.raises(ValueError):
        generate_minutes("syn", A, tr, sp, "test")
