"""Task 4 (part 2) - structured legal minutes built from PREDICTED span roles, without inventing anything.

Input : transcript text + spans [{span_id, turn_id, speaker, text, offset_start, offset_end, role, confidence?}]
        (roles come from the fine-tuned model; `role_source` records where they came from).
Output: sections (key statements, decisions, actions, proposals, documents, dates, risks, open questions) in which
        EVERY item carries its source span (id, speaker, offsets, exact quote).

Rules that keep the minutes honest (each one is unit-tested):
  * owner / deadline are filled ONLY when the text states them; otherwise 'not stated'. An explicit 'we have not
    assigned a person / agreed a deadline' is kept as such. The chair is never assumed to be the owner.
  * a RECOMMENDATION is a proposal, never a task. A later decision can mark it 'adopted' or 'not adopted'.
  * a negative decision ('we have not agreed to send X') is shown as a decision NOT to act, and creates no task.
  * 'I will not ...' is a commitment NOT to do something, listed apart from pending work.
  * later cancellation / revision cues ('cancel', 'no longer', 'moved to ...') change the status of the earlier
    item they overlap with; the old item stays visible with 'superseded by'.
  * a date inside a FACT is a date mentioned in discussion, not a deadline.
  * the minutes never state that a payment (or any fact) happened - statements stay attributed to their speaker.
  * suspicious role predictions (e.g. text starting 'Decision:' predicted as something else) are listed as warnings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ner import extract_entities
from .search import content_terms

ROLES = ["OTHER", "FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION", "DOCUMENT_STATUS", "ACTION_ITEM", "DECISION",
         "RECOMMENDATION", "OPEN_QUESTION", "RISK", "SCHEDULED_EVENT", "DEADLINE"]
STATEMENT_ROLES = {"FACT", "DOCUMENT_STATUS", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION"}

_GENERIC = {"decision", "agree", "agreed", "will", "please", "note", "meeting", "need", "want", "suggest", "also", "make", "keep",
            "send", "use", "take", "record", "work", "ensure", "tomorrow", "today"}
NEG_DECISION = re.compile(r"\b(?:have|has|had|did|do|does|will|would|are|is|were)\s+not\s+(?:yet\s+)?(?:agreed?|approved?|authori[sz]ed|decided|to\b)|"
                          r"\bno\s+one\s+is\s+authori[sz]ed\b|\bnot\s+agreed\b|\bdecided\s+not\b|\brejected?\b|\bdeclined?\b", re.I)
NEG_COMMIT = re.compile(r"\b(?:will not|won't|shall not|do not|don't|cannot|refuse to|not going to)\b", re.I)
CANCEL_CUE = re.compile(r"\b(cancel(?:l?ed)?|no longer|drop(?:ped)?|withdraw(?:n)?|scrap(?:ped)?|call(?:ed)? off|abandon(?:ed)?|"
                        r"not going ahead|do not (?:need|proceed)|forget (?:about )?)\b", re.I)
REVISE_CUE = re.compile(r"\b(revis(?:e|ed|ion)|chang(?:e|ed)|moved? (?:it )?to|postpon(?:e|ed)|reschedul(?:e|ed)|extend(?:ed)?|"
                        r"replac(?:e|ed)|brought forward|instead)\b", re.I)
UNASSIGNED_CUE = re.compile(r"\b(?:not|no)\b[^.]{0,40}\bassign(?:ed|ment)?\b|\bunassigned\b|\bno (?:one|person|owner)\b[^.]{0,30}\b(?:assigned|responsible)\b", re.I)
NO_DEADLINE_CUE = re.compile(r"(?:\bno\b|\bnot\b)[^.]{0,35}\bdeadline\b|\bdeadline\b[^.]{0,35}\b(?:not|no)\b|"
                             r"\bnot (?:yet )?(?:set|agreed|fixed)\b[^.]{0,20}\b(?:date|deadline)\b", re.I)
ACCEPT = re.compile(r"^\s*(?:I|we)\s+(?:accept|agree to|acknowledge)\b[^.]*\b(?:action|task|that)\b", re.I)
CONDITIONAL = re.compile(r"^\s*(if|unless)\b", re.I)
TRIGGER = re.compile(r"\b(after|once|when|following)\s+([^.,;]+)", re.I)
DEADLINE_INLINE = re.compile(r"\b(?:by|before|until|no later than|on or before)\s+([^.,;]+)", re.I)
TENTATIVE = re.compile(r"\b(could we|should we|suggest|propos|might|maybe|perhaps|what about|how about|would it be)\b", re.I)
DOC_VERB = re.compile(r"\b(?:collect|obtain|get|locate|retrieve|request|ask for|provide|supply|produce|bring)\s+(?:a\s+|an\s+|the\s+|any\s+|all\s+)?"
                      r"(?P<doc>[^.;,]*?)(?=\s+(?:relating|related|and send|to\s+[A-Z]|for\s|so\b|which|that|by\b|before\b|after\b)|[.;,]|$)", re.I)
DOC_NOUN = re.compile(r"\b(statements?|entries|advice|certificate|copy|copies|records?|documents?|deed|agreement|invoice|receipt|letter|notice|"
                      r"order|bank|contract|report|file)\b", re.I)
STATUS_GAP = re.compile(r"\b(not checked|missing|not available|not received|unavailable|lost|destroyed|illegible|incomplete|has not arrived|"
                        r"not provided|no copy|only copy)\b", re.I)
IMPERATIVE_STOP = {"i", "we", "the", "a", "an", "if", "it", "this", "that", "there", "they", "he", "she", "you", "our", "my", "and", "but",
                   "so", "also", "these", "those", "no", "not", "yes", "agreed", "ok", "okay"}


@dataclass
class Span:
    span_id: str
    turn_id: str
    speaker: str
    text: str
    start: int
    end: int
    role: str
    confidence: float | None = None


def _terms(text: str) -> set[str]:
    return {t for t in content_terms(text) if t not in _GENERIC and len(t) > 2}


def _overlap(a: str, b: str) -> int:
    return len(_terms(a) & _terms(b))


def parse_header(transcript: str) -> dict:
    date = None
    m = re.search(r"Meeting date:\s*([^.\n]+?)(?:\.|\n|$)", transcript)
    if m:
        ents = [e for e in extract_entities(m.group(1)) if e.label == "DATE" and e.value]
        date = ents[0].value if ents else None
    participants = {}
    m = re.search(r"Speakers?:\s*([^\n]+)", transcript)
    if m:
        for name, role in re.findall(r"([A-Z][a-z]+)\s*\(([^)]+)\)", m.group(1)):
            participants[name] = role
    return {"meeting_date": date, "participants": participants}


def _src(scope: str, meeting_id: str, s: Span) -> dict:
    return {"span_id": s.span_id, "turn_id": s.turn_id, "speaker": s.speaker, "role": s.role, "confidence": s.confidence,
            "low_confidence": s.confidence is not None and s.confidence < 0.5, "start": s.start, "end": s.end, "quote": s.text,
            "uri": f"vaidh-meeting://{scope}/{meeting_id}#{s.span_id}:{s.start}-{s.end}"}


def _dates_in(text: str) -> list[dict]:
    return [{"text": e.text, "iso": e.value} for e in extract_entities(text) if e.label == "DATE"]


def generate_minutes(meeting_id: str, scope: str, transcript: str, spans: list[dict], role_source: str) -> dict:
    sp = [Span(s["span_id"], s["turn_id"], s["speaker"], s["text"], s["offset_start"], s["offset_end"],
               s.get("role") or s.get("label"), s.get("confidence")) for s in spans]
    sp.sort(key=lambda s: s.start)
    for s in sp:                                              # quotes must be exact transcript slices
        if transcript[s.start:s.end] != s.text:
            raise ValueError(f"span {s.span_id}: text is not the transcript slice at its offsets")
        if s.role not in ROLES:
            raise ValueError(f"span {s.span_id}: unknown role {s.role!r}")
    hdr = parse_header(transcript)
    names = list(hdr["participants"]) or sorted({s.speaker for s in sp})
    S = lambda s: _src(scope, meeting_id, s)
    warnings: list[dict] = []

    # ------------------------------------------------------------------ actions
    actions: list[dict] = []
    commitments_not: list[dict] = []
    for i, s in enumerate(sp):
        if s.role != "ACTION_ITEM":
            continue
        t = s.text
        if ACCEPT.match(t):                                    # acknowledgement of an earlier assignment
            prior = next((a for a in reversed(actions) if a["owner"] == s.speaker and a["assigned_by"] not in (None, s.speaker)
                          and not a["accepted"]), None)
            if prior:                                         # the acceptance covers every action given to this person in that turn
                for a in actions:
                    if a["source"]["turn_id"] == prior["source"]["turn_id"] and a["owner"] == s.speaker and not a["accepted"]:
                        a["accepted"] = True; a["accepted_source"] = S(s)
                continue
        if NEG_COMMIT.search(t) and re.match(r"^\s*(I|we)\b", t, re.I):
            commitments_not.append({"owner": s.speaker if re.match(r"^\s*I\b", t) else "team (collective)", "text": t, "source": S(s)})
            continue
        owner, assigned_by, owner_basis = None, None, "not stated"
        for n in names:
            if re.match(rf"^\s*{n}\b[,:]?\s*(?:please|will|to|can you|could you|shall)\b", t, re.I):
                owner, assigned_by, owner_basis = n, s.speaker, f"named in the span ('{n}')"
                break
        if owner is None and (re.match(r"^\s*(?:I|I'll|I’ll)\b", t) or
                              (CONDITIONAL.match(t) and re.search(r"[,;]\s*(?:then\s+)?(?:I|I'll|I’ll)\s*(?:will|shall|'ll|’ll|can)?\b", t))):
            owner, assigned_by, owner_basis = s.speaker, s.speaker, "first-person commitment by the speaker"
        elif owner is None and re.match(r"^\s*we\b", t, re.I) and not re.search(r"\bsomeone|somebody|anyone\b", t, re.I):
            owner, owner_basis = "team (collective; no individual named)", "'we' - no individual named"
        elif owner is None and re.search(r"\b(someone|somebody|anyone|a person)\b", t, re.I):
            owner_basis = "the text says 'someone' - nobody named"
        elif owner is None:                                    # imperative continuation inside the same turn
            first = re.match(r"\s*(\w+)", t)
            prev = next((a for a in reversed(actions) if a["source"]["turn_id"] == s.turn_id), None)
            if first and first.group(1).lower() not in IMPERATIVE_STOP and prev and prev["owner_is_named"]:
                owner, assigned_by, owner_basis = prev["owner"], s.speaker, f"continuation of the assignment to {prev['owner']} in the same turn"
        # explicit statements about missing owner / deadline in the next spans of the same turn
        owner_explicit_none = deadline_explicit_none = False
        for nxt in sp[i + 1:i + 4]:
            if nxt.turn_id != s.turn_id:
                break
            if nxt.role == "ACTION_ITEM" and nxt is not s and re.match(r"^\s*(I|we|\w+,)\b", nxt.text):
                break
            if UNASSIGNED_CUE.search(nxt.text):
                owner_explicit_none = True
            if NO_DEADLINE_CUE.search(nxt.text):
                deadline_explicit_none = True
        if UNASSIGNED_CUE.search(t):
            owner_explicit_none = True
        if NO_DEADLINE_CUE.search(t):
            deadline_explicit_none = True
        if owner_explicit_none and owner in (None, "team (collective; no individual named)"):
            owner, owner_basis = None, "explicitly unassigned in the meeting"
        # deadline: adjacent DEADLINE span, else inline 'by <date>'
        deadline, dl_src = None, None
        nxt = sp[i + 1] if i + 1 < len(sp) else None
        if nxt and nxt.role == "DEADLINE" and nxt.turn_id == s.turn_id:
            ds = _dates_in(nxt.text)
            deadline = {"text": nxt.text, "iso": ds[0]["iso"] if ds else None}
            dl_src = S(nxt)
        else:
            m = DEADLINE_INLINE.search(t)
            ds = _dates_in(m.group(1)) if m else []
            if ds:
                deadline = {"text": m.group(0), "iso": ds[0]["iso"]}
        trig = TRIGGER.search(t)
        actions.append({
            "text": t, "owner": owner or "not stated", "owner_display": owner or ("not stated (explicitly unassigned in the meeting)" if owner_basis.startswith("explicitly") else "not stated"), "owner_is_named": owner is not None and not str(owner).startswith("team"),
            "owner_basis": owner_basis, "assigned_by": assigned_by,
            "deadline": deadline if deadline else None,
            "deadline_display": (deadline["iso"] or deadline["text"]) if deadline else
                                ("not stated (explicitly none agreed)" if deadline_explicit_none else "not stated"),
            "deadline_source": dl_src, "condition": t if CONDITIONAL.match(t) else None,
            "depends_on": trig.group(0) if trig else None, "accepted": False, "accepted_source": None,
            "status": "pending", "superseded_by": None, "source": S(s)})

    # ------------------------------------------------------------------ decisions
    decisions: list[dict] = []
    for s in sp:
        if s.role != "DECISION":
            continue
        neg = bool(NEG_DECISION.search(s.text))
        decisions.append({"text": s.text, "summary": re.sub(r"^\s*Decision:\s*", "", s.text, flags=re.I),
                          "polarity": "negative (something was NOT approved)" if neg else "positive",
                          "status": "in force", "superseded_by": None, "source": S(s)})

    # ------------------------------------------------------------------ proposals (tentative) and their disposition
    proposals: list[dict] = []
    for s in sp:
        if s.role != "RECOMMENDATION":
            continue
        disp, by = "open - a proposal, not a commitment", None
        for d, ds in ((d, next(x for x in sp if x.span_id == d["source"]["span_id"])) for d in decisions):
            if ds.start > s.start and _overlap(s.text, d["text"]) >= 2:
                if d["polarity"].startswith("negative"):
                    disp, by = "not adopted", d["source"]
                else:
                    disp, by = "adopted by a later decision", d["source"]
                break
        proposals.append({"text": s.text, "tentative_wording": bool(TENTATIVE.search(s.text)), "speaker": s.speaker,
                          "disposition": disp, "decided_in": by, "source": S(s)})

    # ------------------------------------------------------------------ later cancellations / revisions
    def link_later(kind_items: list[dict], by: Span, cue: re.Pattern, status: str):
        """A cancel/revise cue already tells us the span refers to something earlier, so one shared content term is enough -
        but only if exactly one earlier item is the best match; ties are NOT linked (a warning is raised instead)."""
        scored = []
        for it in kind_items:
            if it["source"]["start"] >= by.start or it["status"] in ("cancelled", "revised"):
                continue
            ov = _overlap(by.text, it["text"])
            if ov >= 1:
                scored.append((ov, it))
        if not scored:
            return None
        scored.sort(key=lambda x: -x[0])
        if len(scored) > 1 and scored[0][0] == scored[1][0]:
            warnings.append({"span_id": by.span_id, "warning": "cancellation/revision cue matches several earlier items equally; not linked automatically"})
            return "ambiguous"
        it = scored[0][1]
        it["status"], it["superseded_by"] = status, S(by)
        return it
    for s in sp:
        if s.role in ("DECISION", "ACTION_ITEM", "DEADLINE", "RECOMMENDATION"):
            if CANCEL_CUE.search(s.text):
                if link_later(actions, s, CANCEL_CUE, "cancelled") is None:
                    link_later(decisions, s, CANCEL_CUE, "cancelled")
            elif REVISE_CUE.search(s.text):
                hit = link_later(actions, s, REVISE_CUE, "revised")
                if hit is None:
                    hit = link_later(decisions, s, REVISE_CUE, "revised")
                ds = _dates_in(s.text)
                if isinstance(hit, dict) and ds and "deadline_display" in hit:        # keep the old date visible, show the new one as current
                    hit["revised_deadline"] = {"iso": ds[0]["iso"], "text": ds[0]["text"], "previous": hit["deadline_display"]}

    # ------------------------------------------------------------------ statements, questions, risks, dates
    key_statements = [{"role": s.role, "speaker": s.speaker, "text": s.text, "attribution": f"stated by {s.speaker}; not verified",
                       "source": S(s)} for s in sp if s.role in STATEMENT_ROLES]
    open_questions = [{"speaker": s.speaker, "text": s.text, "note": "raised in the meeting; no resolution is inferred", "source": S(s)}
                      for s in sp if s.role == "OPEN_QUESTION"]
    risks = [{"speaker": s.speaker, "text": s.text, "source": S(s)} for s in sp if s.role == "RISK"]
    dates = []
    for a in actions:
        if a["deadline"]:
            dates.append({"kind": "deadline", "iso": a["deadline"]["iso"], "text": a["deadline"]["text"], "for": a["text"], "source": a["deadline_source"] or a["source"]})
    attached = {a["deadline_source"]["span_id"] for a in actions if a["deadline_source"]}
    for s in sp:
        if s.role == "SCHEDULED_EVENT":
            ds = _dates_in(s.text)
            dates.append({"kind": "scheduled_event", "iso": ds[0]["iso"] if ds else None, "text": s.text,
                          "note": "" if ds else "no calendar date in the text (relative or missing); left unresolved", "source": S(s)})
        elif s.role == "DEADLINE" and s.span_id not in attached:
            ds = _dates_in(s.text)
            dates.append({"kind": "deadline_unattached", "iso": ds[0]["iso"] if ds else None, "text": s.text, "source": S(s)})
            warnings.append({"span_id": s.span_id, "warning": "DEADLINE span could not be attached to an action in the same turn"})
        elif s.role in STATEMENT_ROLES:
            for d in _dates_in(s.text):
                dates.append({"kind": "date_mentioned_in_discussion", "iso": d["iso"], "text": d["text"],
                              "note": "a date stated in a discussion point - not a deadline", "source": S(s)})

    # ------------------------------------------------------------------ documents
    required_docs, status_notes = [], []
    for a in actions + [{"text": p["text"], "owner": "not stated", "deadline_display": "not stated", "source": p["source"], "_proposal": True} for p in proposals]:
        for m in DOC_VERB.finditer(a["text"]):
            raw = m.group("doc").strip()
            for part in re.split(r"\s+and\s+(?:any\s+|all\s+)?|\s*,\s*", raw):
                part = re.sub(r"^(?:any|all|the|a|an)\s+", "", part.strip(), flags=re.I)
                if part and DOC_NOUN.search(part) and len(part.split()) <= 9:
                    required_docs.append({"document": part, "need": "proposed (not committed)" if a.get("_proposal") else
                                          ("to be obtained" if not re.search(r"\bsend\b", a["text"], re.I) else "to be collected and sent"),
                                          "owner": a["owner"], "due": a["deadline_display"], "source": a["source"]})
    for s in sp:
        if s.role == "DOCUMENT_STATUS" and DOC_NOUN.search(s.text):
            status_notes.append({"text": s.text, "gap_signal": bool(STATUS_GAP.search(s.text)), "speaker": s.speaker, "source": S(s)})

    # ------------------------------------------------------------------ consistency warnings (possible role errors)
    for s in sp:
        if re.match(r"^\s*Decision:", s.text) and s.role != "DECISION":
            warnings.append({"span_id": s.span_id, "warning": f"starts with 'Decision:' but predicted {s.role}"})
        if s.confidence is not None and s.confidence < 0.5:
            warnings.append({"span_id": s.span_id, "warning": f"low role confidence ({s.confidence:.2f}) for {s.role}"})
        if s.role == "ACTION_ITEM" and not any(a["source"]["span_id"] == s.span_id for a in actions) and \
                not any(c["source"]["span_id"] == s.span_id for c in commitments_not) and not ACCEPT.match(s.text):
            warnings.append({"span_id": s.span_id, "warning": "ACTION_ITEM was not turned into an action"})
    for a in actions:
        if a["owner"] == "not stated" and a["owner_basis"] == "not stated":
            warnings.append({"span_id": a["source"]["span_id"], "warning": "action has no stated owner"})

    return {"meeting_id": meeting_id, "scope": scope, "meeting_date": hdr["meeting_date"], "participants": hdr["participants"],
            "role_source": role_source,
            "counts": {r: sum(s.role == r for s in sp) for r in ROLES},
            "key_statements": key_statements, "decisions": decisions, "actions": actions,
            "commitments_not_to_do": commitments_not, "proposals": proposals, "open_questions": open_questions,
            "risks": risks, "required_documents": required_docs, "document_status_notes": status_notes,
            "dates": dates, "warnings": warnings,
            "disclaimer": "Statements are attributed to their speakers. These minutes do not establish that any payment or fact occurred."}


def render_markdown(m: dict) -> str:
    L = [f"# Minutes - {m['meeting_id']} ({m['scope']})", ""]
    if m["role_source"].startswith("gold"):
        L += ["> **DEMO ONLY - roles are the supplied gold labels, not model predictions.**", ""]
    L += [f"Meeting date: {m['meeting_date'] or 'not stated'} | Participants: " +
          (", ".join(f"{k} ({v})" for k, v in m["participants"].items()) or "not stated") + f" | Roles from: `{m['role_source']}`", ""]
    ref = lambda src: f"[{src['span_id']}]"
    L.append("## Decisions")
    L += [f"- {d['summary']} - *{d['polarity']}; {d['status']}* {ref(d['source'])}" +
          (f" (superseded by {ref(d['superseded_by'])})" if d["superseded_by"] else "") for d in m["decisions"]] or ["- none recorded"]
    L += ["", "## Pending actions (owner / deadline only where stated)"]
    for a in m["actions"]:
        extra = ("; accepted by owner " + ref(a["accepted_source"])) if a["accepted"] else ""
        extra += f"; condition: {a['condition']}" if a["condition"] else ""
        extra += f"; depends on: {a['depends_on']}" if a["depends_on"] else ""
        if a.get("revised_deadline"):
            extra += f"; REVISED deadline {a['revised_deadline']['iso'] or a['revised_deadline']['text']} (was {a['revised_deadline']['previous']})"
        L.append(f"- **{a['status'].upper()}** {a['text']} | owner: {a['owner_display']} | deadline: {a['deadline_display']}{extra} {ref(a['source'])}" +
                 (f" (superseded by {ref(a['superseded_by'])})" if a["superseded_by"] else ""))
    if not m["actions"]:
        L.append("- none recorded")
    L += ["", "## Commitments NOT to do something"] + ([f"- {c['owner']}: {c['text']} {ref(c['source'])}" for c in m["commitments_not_to_do"]] or ["- none"])
    L += ["", "## Proposals (not commitments)"] + [f"- {p['text']} - **{p['disposition']}** {ref(p['source'])}" +
                                                   (f" via {ref(p['decided_in'])}" if p["decided_in"] else "") for p in m["proposals"]]
    L += ["", "## Documents needed / status"]
    L += [f"- NEEDED: {d['document']} ({d['need']}; owner: {d['owner']}; due: {d['due']}) {ref(d['source'])}" for d in m["required_documents"]]
    L += [f"- STATUS: {d['text']} {ref(d['source'])}" for d in m["document_status_notes"]]
    L += ["", "## Dates"] + [f"- {d['kind']}: {d['iso'] or d['text']} - {d.get('for') or d.get('note') or d['text']} {ref(d['source'])}" for d in m["dates"]]
    L += ["", "## Risks"] + ([f"- {r['text']} {ref(r['source'])}" for r in m["risks"]] or ["- none recorded in the predicted roles"])
    L += ["", "## Open questions"] + ([f"- {q['text']} {ref(q['source'])}" for q in m["open_questions"]] or ["- none"])
    L += ["", "## Key statements (attributed, not verified)"] + [f"- {s['speaker']} [{s['role']}]: {s['text']} {ref(s['source'])}" for s in m["key_statements"]]
    if m["warnings"]:
        L += ["", "## Warnings for the reviewer"] + [f"- {w['span_id']}: {w['warning']}" for w in m["warnings"]]
    L += ["", f"_{m['disclaimer']}_"]
    return "\n".join(L)
