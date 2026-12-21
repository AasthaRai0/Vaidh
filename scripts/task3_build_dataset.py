"""Task 3 - build data_checked/reranker_pairs.jsonl from the AI-drafted specs below.

IMPORTANT: these specs are AI-SUGGESTED drafts (the assignment allows that) and every row is written with
checked=false. You must read each passage in its source context and confirm / flip / drop the label with

    python scripts/task3_review.py

Training refuses to run on unchecked rows (unless --allow-unchecked, for a dry run only).

Each question comes from ONE train document (= one case family in this corpus). Passages are exactly the
retrieval chunks of Task 1/2, so offsets are exact. 'hard' negatives share topic words with the question
but address a different issue; 'easy' negatives are unrelated.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh import config
from vaidh.corpus import load_documents, build_chunks
from vaidh.search import content_terms
from vaidh.rerank import validate_dataset, save_rows

KH, KN, PA, KA, DE, BSE = ("sc-f779aac6b4d00d4a", "sc-a2ed0c333c005b26", "sc-1b274f17b9d58518",
                           "sc-737608da632f41d1", "sc-51146cb6f2d4a901", "sc-71a194b827fe7b96")
GEB, DEEP, BHA = "sc-8dc1834aef48911f", "sc-2a0201a6338e4e2f", "sc-52db978f071281c1"

SPECS = [
 # ---------------------------------------------------------------- TRAIN families
 dict(q="T1", split="train", question="If one side says the contract is void because making it was illegal, can the arbitration clause inside that contract still send the dispute to arbitrators?",
  rel=[(f"{KH}:11754-12536", "States that where a party says the contract is void ab initio (e.g. illegal) the arbitration clause cannot operate because it falls with the contract."),
       (f"{KH}:10695-11753", "States the principle that when an agreement is invalid every part including the arbitration clause is invalid, and introduces the Heyman v Darwins rule.")],
  neg=[(f"{KH}:34003-34993", "hard", "Shares 'arbitration' and 'contract' but discusses whether clause-8 rights can be assigned, not whether the arbitration clause survives an illegal contract."),
       (f"{BSE}:26755-27914", "hard", "Bye-law text on referring member disputes to arbitration; says nothing about illegality of the main contract."),
       (f"{KH}:31051-32110", "hard", "Import-licence form fields (country of origin, goods) from the same case; no arbitration-clause reasoning."),
       ("sc-6e67584e2c0476ab:18125-19429", "easy", "Labour-court inference about documents; unrelated.")]),
 dict(q="T2", split="train", question="Can a party hand over its rights under a contract to someone else, and what is the position for its obligations?",
  rel=[(f"{KH}:27980-29012", "Directly states the rule: rights are assignable unless personal in nature, obligations cannot be assigned without the promisee's consent (novation).")],
  neg=[(f"{KN}:22382-23410", "hard", "Contract-law passage about extension of time for performance under s.63, not assignment."),
       (f"{KH}:24061-24709", "hard", "Statutory notification power under the Forward Contracts Act; 'transferable' is used in a different sense and assignment of rights is not discussed."),
       (f"{KH}:11754-12536", "hard", "Same case and 'contract' vocabulary, but about void contracts and arbitration clauses."),
       (f"{DE}:12423-13397", "easy", "Limitation Act s.14 reasoning; unrelated.")]),
 dict(q="T3", split="train", question="Does a seller lose the right to insist that time was of the essence if the parties keep negotiating after the deadline has passed?",
  rel=[(f"{KN}:19972-21133", "Applies Webb's case: time-of-essence can be waived by the purchaser's conduct, and negotiations after the deadline mean time is no longer of the essence.")],
  neg=[(f"{KN}:15860-16863", "hard", "Same case; about when earnest money can be forfeited under the auction clause, not waiver of time."),
       (f"{PA}:18598-19597", "hard", "Time and extension of payment, but after a specific-performance decree (equitable discretion), not contractual time-of-essence."),
       (f"{KN}:5465-6617", "hard", "Letter exchange between the parties (facts); no legal reasoning on time."),
       (f"{BSE}:19453-20474", "easy", "Exchange rules on lien over a member's security; unrelated.")]),
 dict(q="T4", split="train", question="Can a public authority keep a bidder's large deposit after cancelling the allotment when it suffered no loss, or does Article 14 stop that?",
  rel=[(f"{KN}:32399-33406", "Holds that forfeiting Rs 78 lakh without any loss would be arbitrary for a public authority and that Article 14 applies in the field of contract here.")],
  neg=[(f"{KN}:5465-6617", "hard", "The bidder's reply letter (facts) in the same dispute; no discussion of Article 14 or forfeiture law."),
       (f"{KN}:7260-8780", "hard", "Procedural history of the High Court proceedings; no holding on forfeiture or Article 14."),
       (f"{KN}:1521-2561", "hard", "Reproduces auction terms; states clauses but does not decide whether forfeiture without loss is arbitrary."),
       (f"{KA}:9101-10562", "easy", "Limitation argument in a lease case; unrelated.")]),
 dict(q="T6", split="train", question="If the buyer under a decree for specific performance of a sale of land does not pay the price within the time allowed, what can the seller do under the Specific Relief Act?",
  rel=[(f"{PA}:4991-6397", "Quotes Section 28: the vendor may apply in the same suit to have the contract rescinded when the purchaser does not pay within the period allowed by the decree.")],
  neg=[(f"{PA}:3493-4989", "hard", "Same Act; discusses Section 16 grounds that BAR specific performance, not what happens after a decree when payment is missed."),
       (f"{PA}:1261-2409", "hard", "Procedural history of the appeals; no statement of the vendor's remedy."),
       (f"{KA}:2039-2598", "hard", "Lessee failed to pay instalments and the lease was terminated - a different relationship and statute."),
       ("sc-6e67584e2c0476ab:18125-19429", "easy", "Labour-court inference about documents; unrelated.")]),
 dict(q="T7", split="train", question="Should a court extend the time for depositing the balance price years after a specific-performance decree when the delay was not the seller's fault?",
  rel=[(f"{PA}:18598-19597", "Holds that extending time after 5 years of the decree, with no fault of the vendor, would defeat the stringent and equitable nature of specific performance.")],
  neg=[(f"{PA}:3493-4989", "hard", "Same case; Section 16 statutory bars to specific performance, not extension of time after decree."),
       (f"{KN}:19972-21133", "hard", "Mentions time and waiver, but in a contractual time-of-essence setting, not a court's power after a decree."),
       (f"{KA}:9101-10562", "hard", "Time limits (three years) for filing a suit; not about extending time to pay under a decree."),
       (f"{BSE}:19453-20474", "easy", "Exchange rules on lien; unrelated.")]),
 dict(q="T8", split="train", question="From which date does a lessee's right to sue start running for limitation when the lease has been terminated?",
  rel=[(f"{KA}:23130-24377", "Applies the principle to the facts: the right to sue first accrued on the date of termination (13 Dec 1978), and even dispossession did not delay it."),
       (f"{KA}:19266-20513", "Explains 'right to sue': it accrues when the right is infringed or clearly threatened, i.e. when the cause of action arises.")],
  neg=[(f"{KA}:643-2037", "hard", "Facts about the plot granted on lease; no limitation analysis."),
       (f"{KA}:17999-19264", "hard", "Discusses an admission in a letter about possession; not when the right to sue accrues."),
       (f"{DE}:8132-9032", "hard", "Limitation Act s.14 and Order XXIII - limitation topic, but about excluding earlier proceedings."),
       (f"{BSE}:22190-23014", "easy", "Exchange bye-law on contracts subject to rules; unrelated.")]),
 dict(q="T9", split="train", question="If a government order is illegal, can the person affected simply ignore it, or does it stay effective until a court sets it aside?",
  rel=[(f"{KA}:25505-26977", "Quotes the rule that an order bears no brand of invalidity: it remains effective until set aside by a court, even if invalidity is plainly visible.")],
  neg=[("sc-2b81e6d39b3451b3:72088-73170", "hard", "About an order lacking reasons; does not address whether an invalid order must be set aside before it can be disregarded."),
       (f"{KA}:643-2037", "hard", "Facts about the grant and the lessee's default; no legal rule about invalid orders."),
       (f"{KA}:5205-6427", "hard", "Describes the third suit filed; procedural history only."),
       (f"{BSE}:22190-23014", "easy", "Exchange bye-law on contracts subject to rules; unrelated.")]),
 dict(q="T10", split="train", question="What conditions must be satisfied before the time spent on an earlier court case can be left out when counting the limitation period?",
  rel=[(f"{DE}:10043-11093", "Lists the five requirements (same party, due diligence and good faith, jurisdictional defect, same matter, court) for the Section 14 benefit."),
       (f"{DE}:8132-9032", "Quotes Section 14 of the Limitation Act setting out when time in a bona fide proceeding is excluded.")],
  neg=[(f"{DE}:1455-2734", "hard", "Facts about the redemption application and earlier suits; no statement of the conditions."),
       (f"{KA}:9101-10562", "hard", "Limitation topic (three-year bar) in a lease case; not exclusion of time."),
       (f"{KA}:22335-23128", "hard", "Article 58 and when the right to sue first accrues; a different limitation question."),
       (f"{KH}:24061-24709", "easy", "Forward Contracts Act notification; unrelated.")]),
 dict(q="T11", split="train", question="Can the plaintiff use Section 14 of the Limitation Act if the earlier suit was dismissed after a decision on the merits rather than for a jurisdictional defect?",
  rel=[(f"{DE}:12423-13397", "States that Section 14 does not apply where the earlier suit failed after adjudication on merits rather than inability of the court to entertain it.")],
  neg=[(f"{DE}:11094-12422", "hard", "Same section but about the meaning of 'good faith', not merits versus jurisdictional dismissal."),
       (f"{DE}:14432-15667", "hard", "Facts about objection to non-impleadment in the written statement."),
       (f"{KA}:24379-25504", "hard", "Argument that a termination is non est; limitation context but not Section 14."),
       (f"{BSE}:22190-23014", "easy", "Exchange bye-law; unrelated.")]),
 dict(q="T12", split="train", question="Does a stock exchange member who has been declared a defaulter keep any interest in his membership card?",
  rel=[(f"{BSE}:31977-32967", "States that a defaulting member can claim no interest in the membership card and can pass none, citing the Privy Council."),
       (f"{BSE}:29404-30396", "Explains that on default the member's rights lapse and vest in the Exchange; membership belongs absolutely to the Exchange.")],
  neg=[(f"{BSE}:25597-26754", "hard", "Bye-laws on appointing arbitrators for disputes between members; not about default or the card."),
       (f"{BSE}:24223-25596", "hard", "Bye-law listing claims the Defaulters' Committee will not entertain; not about the card's ownership."),
       (f"{BSE}:16796-18042", "hard", "Background on the Exchange's rules being framed and approved; no statement on the card."),
       (f"{KA}:643-2037", "easy", "Lease land facts; unrelated.")]),
 # ---------------------------------------------------------------- VALIDATION families (never trained on)
 dict(q="V1", split="validation", question="Can an electricity company use the arbitration clause in its licence against the Electricity Board when the Board is not a party to that licence?",
  rel=[(f"{GEB}:27138-28369", "States that an arbitration clause does not cover a dispute between a party and a non-party, so the clause in the licence cannot be used against the Board."),
       (f"{GEB}:7925-8994", "Records the holding that para 16 contemplates a dispute with the State Government, not the Board, and s.60 cannot substitute the Board.")],
  neg=[(f"{GEB}:22210-23738", "hard", "Describes the provisos to the Rating Committee provision; same statute and parties but not the arbitration-clause question."),
       (f"{GEB}:14483-15554", "hard", "Facts about the show-cause notice and the Rating Committee appointment."),
       (f"{GEB}:39411-40560", "hard", "Discusses Parliament's intention behind section 57A; not arbitration with a non-party."),
       (f"{DEEP}:28615-30059", "easy", "Revisional jurisdiction under s.115 CPC; unrelated.")]),
 dict(q="V2", split="validation", question="When is the Board prevented from appointing a Rating Committee because a dispute is already pending before the Authority?",
  rel=[(f"{GEB}:36049-37305", "Explains that the proviso bars a Rating Committee only if a reference on interpretation between the State Government and licensee is pending and all three conditions are met.")],
  neg=[(f"{GEB}:1595-2222", "hard", "Summary of events: show cause notice then Rating Committee; does not explain the bar."),
       (f"{GEB}:39411-40560", "hard", "Comments on the importance Parliament gave to the Rating Committee; no statement of when it is barred."),
       (f"{GEB}:5799-6843", "hard", "Says para 16 arbitration clause is incorporated in the licence; not the Rating Committee bar."),
       (f"{BHA}:5014-6009", "easy", "Execution of an award decree; unrelated.")]),
 dict(q="V3", split="validation", question="Can a party file an Article 227 petition in the High Court against an order made in an arbitration, given the Arbitration Act's bar on judicial intervention?",
  rel=[(f"{DEEP}:11881-13312", "Explains the non-obstante clause of Section 5 and that Article 226/227 petitions against Section 37 orders would derail the arbitral process."),
       (f"{DEEP}:20456-21474", "Says that approaching the High Court under Article 226/227 against every tribunal order defeats the object of minimising judicial intervention.")],
  neg=[(f"{DEEP}:2866-4204", "hard", "Facts about the arbitrator's order of 9 May 2018; no discussion of Article 227."),
       (f"{DEEP}:1210-2231", "hard", "Facts about the show-cause notice and ban; no legal rule on High Court intervention."),
       (f"{DEEP}:28615-30059", "hard", "Revisional jurisdiction under Section 115 CPC rather than Article 227 and the Arbitration Act."),
       (f"{BHA}:0-1447", "easy", "Case header; unrelated.")]),
 dict(q="V4", split="validation", question="If the arbitrator rejects a jurisdiction objection under Section 16, can the party challenge that immediately or must it wait until the award?",
  rel=[(f"{DEEP}:23241-24285", "Explains that no appeal lies against dismissal of a Section 16 application; the challenge must await the final award and Section 34.")],
  neg=[(f"{DEEP}:2233-2864", "hard", "Mentions a Section 17 application before the Arbitrator; no rule on when a Section 16 order can be challenged."),
       (f"{DEEP}:4206-5276", "hard", "Records how the High Court dealt with a preliminary objection; no statement of the statutory scheme."),
       (f"{DEEP}:8824-10145", "hard", "Respondent's argument on stay orders; not the Section 16 challenge timing."),
       (f"{BHA}:5014-6009", "easy", "Execution of an award decree; unrelated.")]),
 dict(q="V5", split="validation", question="Can a judgment-debtor resist execution of an award decree by arguing that the award was filed in court too late?",
  rel=[(f"{BHA}:7033-8175", "Frames and rejects the contention that the award decree was a nullity because of limitation; the executing court cannot go behind the decree."),
       (f"{BHA}:8176-9412", "Holds that delay in executing the award decree gives no right to challenge execution and the executing court cannot go behind the decree.")],
  neg=[(f"{BHA}:1448-2471", "hard", "Discusses whether the arbitrator filed the award suo motu; not the limitation objection to execution."),
       (f"{BHA}:2472-3475", "hard", "Facts about instalments paid under the award; no ruling on the objection."),
       (f"{DEEP}:23241-24285", "hard", "Says challenges to a Section 16 order wait for the award; different stage and issue."),
       (f"{GEB}:41910-42935", "easy", "Electricity licence arbitration; unrelated.")]),
]

def main():
    docs = load_documents(); chunks = build_chunks(docs)
    by = {c.chunk_id: c for c in chunks}
    rows = []
    for s in SPECS:
        qterms = set(content_terms(s["question"]))
        qfam = by[s["rel"][0][0]].case_family_id          # the QUESTION's family = family of its relevant passage
        items = [(c, 1, None, r) for c, r in s["rel"]] + [(c, 0, t, r) for c, t, r in s["neg"]]
        for cid, label, ntype, reason in items:
            if cid not in by:
                raise SystemExit(f"unknown chunk id {cid} in spec {s['q']}")
            c = by[cid]
            rows.append({"question_id": s["q"], "question": s["question"], "passage": c.text, "chunk_id": cid,
                         "document_id": c.document_id, "offset_start": c.start, "offset_end": c.end,
                         "label": label, "negative_type": ntype, "reason": reason, "family_id": qfam,
                         "passage_family_id": c.case_family_id,
                         "split": s["split"], "shared_question_terms": sorted(qterms & set(content_terms(c.text)))[:12],
                         "labelled_by": "ai_suggested", "checked": False})
    out = config.CHECKED / "reranker_pairs.jsonl"
    existing = {}
    if out.exists():                                   # never discard a human's review work
        for l in open(out, encoding="utf-8"):
            r = json.loads(l); existing[(r["question_id"], r["chunk_id"])] = r
        for r in rows:
            old = existing.get((r["question_id"], r["chunk_id"]))
            if old and old.get("checked") and old["label"] == r["label"]:
                r.update({k: old[k] for k in ("checked", "checked_at", "review_action", "labelled_by") if k in old})
    save_rows(out, rows)
    v = validate_dataset(rows)
    print(json.dumps(v, indent=1)); print("written", out)

if __name__ == "__main__":
    main()
