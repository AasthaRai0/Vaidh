"""Task 1 - rule-based NER + 'meaning-critical word' flags.

Why rules (not a model): the target entities are formulaic (INR amounts, 'D Month YYYY',
'Section N', invoice/PO ids) and every error here changes legal meaning, so we want
deterministic, auditable matches whose offsets we control. Limits are listed in LIMITATIONS.

Offsets are zero-based code points into the *canonical page text* (see pdfio.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

EN_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
HI_MONTHS = "जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर"
_DEV = str.maketrans("०१२३४५६७८९", "0123456789")
_NUM = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"
_NUM_ANY = r"(?:[\d०-९]{1,3}(?:,[\d०-९]{2,3})+|[\d०-९]+)(?:\.[\d०-९]+)?"

LIMITATIONS = [
    "ORG detection relies on a suffix list (Components, Assemblies, Trading, Devices, Ltd, ...): unseen company names are missed.",
    "Dates are only recognised as 'D Month YYYY', numeric D-M-Y / D/M/Y and ISO forms; relative dates ('next Friday') are not.",
    "Amounts need a currency marker (INR / Rs / ₹ / रुपये); bare numbers are not amounts.",
    "Person names are not extracted in Task 1.",
]

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("AMOUNT", re.compile(rf"(?:INR|Rs\.?|₹|रु\.?)\s*{_NUM_ANY}(?:\s*(?:lakh|lakhs|crore|crores))?"
                          rf"|{_NUM_ANY}\s*(?:रुपये|रुपए)")),
    ("DATE", re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{EN_MONTHS})\s*,?\s+\d{{4}}\b"
                        rf"|\b(?:{EN_MONTHS})\s+\d{{1,2}},\s*\d{{4}}\b"
                        rf"|\b\d{{4}}-\d{{2}}-\d{{2}}\b"
                        rf"|\b\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}\b"
                        rf"|[\d०-९]{{1,2}}\s+(?:{HI_MONTHS})\s*,?\s+[\d०-९]{{4}}")),
    ("LAW_REF", re.compile(r"\b(?:Sections?|Sec\.|Articles?|Order|Rule)\s+\d+[A-Z]?(?:\(\w+\))*"
                           r"(?:\s*(?:and|,|to|-)\s*\d+[A-Z]?(?:\(\w+\))*)*"
                           r"|\b(?:[A-Z][A-Za-z]+(?:\s+(?:and|of|the|for)\s+|\s+)){1,6}Act(?:,|\s)\s*\d{4}\b"
                           r"|धारा\s*[\d०-९]+[क-ह]?"
                           r"|[\u0900-\u097f ]{3,60}अधिनियम(?:,?\s*[\d०-९]{4})?")),
    ("REFERENCE_ID", re.compile(r"\b(?=[A-Z0-9-]*\d)[A-Z]{1,5}(?:-[A-Z0-9]+){1,3}\b")),
    ("ORG", re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}))*?\s+"
                       r"(?i:Components|Assemblies|Trading|Devices|Industries|Enterprises|Traders|Corporation|"
                       r"Limited|Ltd\.?|Pvt\.?|Associates|Works|Systems|Technologies)\b")),
]
# ORG: leading words must be Capitalised or ALL-CAPS; only the suffix is case-insensitive
# (so 'ASTER COMPONENTS' titles match but 'payment from Horizon Assemblies' starts at 'Horizon').

# Words whose loss/addition flips meaning. Highlighted in the UI and checked after OCR (Task 1).
CRITICAL_TERMS = re.compile(r"\b(?:not|no|never|only|without|unpaid|partial(?:ly)?|full(?:y)?|disputes?|denies|"
                            r"voluntar(?:y|ily)|pressure)\b|नहीं|केवल|बिना|नही", re.I)


@dataclass
class Entity:
    text: str  # whitespace-collapsed surface text
    label: str
    start: int
    end: int
    value: str | float | None = None  # normalised value (amount in rupees, ISO date, ...)

    def to_dict(self) -> dict:
        return asdict(self)


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_amount(surface: str) -> float | None:
    m = re.search(_NUM_ANY, surface)
    if not m:
        return None
    n = float(m.group().translate(_DEV).replace(",", ""))
    low = surface.lower()
    if "crore" in low:
        n *= 1e7
    elif "lakh" in low:
        n *= 1e5
    return n


_MONTH_NO = {m: i for i, m in enumerate(EN_MONTHS.split("|"), 1)}


def parse_date(surface: str) -> str | None:
    s = surface.translate(_DEV)
    m = re.search(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({EN_MONTHS})\s*,?\s+(\d{{4}})", s)
    if m:
        return f"{int(m.group(3)):04d}-{_MONTH_NO[m.group(2)]:02d}-{int(m.group(1)):02d}"
    m = re.search(rf"({EN_MONTHS})\s+(\d{{1,2}}),\s*(\d{{4}})", s)
    if m:
        return f"{int(m.group(3)):04d}-{_MONTH_NO[m.group(1)]:02d}-{int(m.group(2)):02d}"
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        return s
    return None  # numeric D-M-Y is ambiguous across locales; keep surface text only


def extract_entities(text: str) -> list[Entity]:
    cands: list[Entity] = []
    for label, pat in PATTERNS:
        for m in pat.finditer(text):
            surf = m.group()
            value = parse_amount(surf) if label == "AMOUNT" else parse_date(surf) if label == "DATE" else None
            cands.append(Entity(_collapse(surf), label, m.start(), m.end(), value))
    # resolve overlaps: prefer longer span, then earlier priority in PATTERNS order
    order = {lbl: i for i, (lbl, _) in enumerate(PATTERNS)}
    cands.sort(key=lambda e: (-(e.end - e.start), order[e.label], e.start))
    kept: list[Entity] = []
    for e in cands:
        if all(e.end <= k.start or e.start >= k.end for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e.start)


def critical_terms(text: str) -> list[dict]:
    return [{"text": m.group(), "start": m.start(), "end": m.end()} for m in CRITICAL_TERMS.finditer(text)]


def meaning_check(extracted: str, reference: str) -> dict:
    """Did extraction keep every amount, date and critical word that the reference has? (multiset)"""
    from collections import Counter
    def sig(t):
        ents = extract_entities(t)
        return (Counter((e.label, str(e.value if e.value is not None else e.text)) for e in ents
                        if e.label in ("AMOUNT", "DATE")),
                Counter(m["text"].lower() for m in critical_terms(t)))
    (ea, ec), (ra, rc) = sig(extracted), sig(reference)
    return {"lost_amounts_dates": list((ra - ea).elements()), "added_amounts_dates": list((ea - ra).elements()),
            "lost_critical_words": list((rc - ec).elements()), "added_critical_words": list((ec - rc).elements()),
            "meaning_preserved": not ((ra - ea) or (ea - ra) or (rc - ec))}
