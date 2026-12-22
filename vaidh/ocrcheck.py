"""OCR safety net for IDENTIFIERS (found while preparing the submission).

Problem: on the Hindi scan, Tesseract(hin+eng) read the invoice reference 'OCR-2026-004' as '000२-2026-004'. The page-level CER was
only ~1.3%, and ner.meaning_check() looks at amounts, dates and critical words - not identifiers - so nothing flagged it.
  identifier_check  : did every reference id of the reference text survive extraction? (same idea as meaning_check)
  repair_identifiers: second, English-only OCR pass reads Latin identifiers correctly; where the primary text has a token with the
                      same year/number skeleton but a broken prefix, the prefix is taken from the English pass.
Limits: handles identifiers shaped LETTERS-YYYY-NNN only; an English pass may append a stray digit (the Devanagari danda read as '1'),
so the number part is compared by prefix. Anything else is left untouched and still reported by identifier_check.
"""
from __future__ import annotations

import re
from collections import Counter

from .ner import extract_entities

_SKELETON = re.compile(r"(\S{1,8})-(\d{4})-(\d{2,4})")
_LATIN_ID = re.compile(r"\b([A-Z]{2,6})-(\d{4})-(\d{2,5})\b")


def identifiers(text: str) -> list[str]:
    return [e.text for e in extract_entities(text) if e.label == "REFERENCE_ID"]


def identifier_check(extracted: str, reference: str) -> dict:
    r, e = Counter(identifiers(reference)), Counter(identifiers(extracted))
    lost, added = list((r - e).elements()), list((e - r).elements())
    return {"reference_ids": sorted(r.elements()), "lost": lost, "added": added, "ids_preserved": not lost and not added}


def repair_identifiers(primary: str, latin_pass: str) -> tuple[str, list[dict]]:
    latin = _LATIN_ID.findall(latin_pass)
    changes: list[dict] = []

    def fix(m: re.Match) -> str:
        pre, mid, tail = m.groups()
        if re.fullmatch(r"[A-Z]{2,6}", pre):
            return m.group(0)                                   # already a clean Latin prefix
        for lp, lm, lt in latin:
            if lm == mid and (lt.startswith(tail) or tail.startswith(lt)):
                new = f"{lp}-{mid}-{tail}"
                changes.append({"from": m.group(0), "to": new, "evidence_from_english_pass": f"{lp}-{lm}-{lt}"})
                return new
        return m.group(0)

    return _SKELETON.sub(fix, primary), changes
