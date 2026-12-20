"""Task 1 - turn PDF pages into text *with* a character -> bounding-box map.

Why a box map: every extracted value (amount, date, ...) must be clickable and open the
exact place on the original page. Both native extraction and OCR therefore build the page
text from words that each carry a PDF-point bounding box.

Canonical page text = NFKC-normalised words joined with ' ' inside a line and '\n' between
lines (NFKC turns ligatures such as 'ﬁ' into 'fi', which would otherwise break searching).
All offsets in this project for client PDFs are zero-based code points into this text.
"""
from __future__ import annotations

import io
import unicodedata
from dataclasses import dataclass, field

import pymupdf  # PyMuPDF


class ExtractionError(Exception):
    """Raised with the failing *step* so the UI / logs can say what went wrong (Task 5)."""

    def __init__(self, step: str, message: str, path: str = ""):
        super().__init__(f"[{step}] {message}")
        self.step, self.message, self.path = step, message, path


@dataclass
class Word:
    start: int
    end: int
    bbox: tuple  # (x0, y0, x1, y1) in PDF points, origin top-left
    conf: float | None = None  # OCR confidence 0-100, None for native text


@dataclass
class PageText:
    pdf_path: str
    page: int  # 1-based viewer page number
    method: str  # 'native' | 'ocr'
    lang: str
    text: str
    words: list[Word] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)  # every method tried + why it was accepted/rejected

    def to_json(self) -> dict:
        return {
            "pdf_path": self.pdf_path, "page": self.page, "method": self.method, "lang": self.lang,
            "text": self.text, "quality": self.quality, "attempts": self.attempts,
            "words": [[w.start, w.end, list(w.bbox), w.conf] for w in self.words],
        }

    @staticmethod
    def from_json(d: dict) -> "PageText":
        return PageText(d["pdf_path"], d["page"], d["method"], d["lang"], d["text"],
                        [Word(s, e, tuple(b), c) for s, e, b, c in d["words"]],
                        d.get("quality", {}), d.get("attempts", []))


# ----------------------------------------------------------------------------- quality
_PUNCT_LEAD = "()[]{},.;:-\u2013\u2014\u2018\u2019\u201c\u201d\"'0123456789"


def devanagari_matra_start_ratio(text: str) -> float:
    """Share of Devanagari words that START with a dependent vowel sign / virama.

    In correct Hindi this is ~0 (a matra must follow a consonant). Legacy-font PDFs often
    extract as valid-looking Devanagari where e.g. 'वह' becomes 'िह', so a plain
    'is it Devanagari?' test passes although the text is wrong (found on Hindi Act page 2).
    """
    words = [w for w in text.split() if any("\u0900" <= c <= "\u097f" for c in w)]
    if not words:
        return 0.0

    def bad(w: str) -> bool:
        c = w.lstrip(_PUNCT_LEAD)[:1]
        return bool(c) and ("\u093e" <= c <= "\u094d" or c in "\u0901\u0902\u0903")

    return sum(bad(w) for w in words) / len(words)


def text_quality(text: str, lang: str) -> dict:
    """Cheap corruption detector. Returns {'ok': bool, 'reason': str, ...numbers}."""
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n < 20:
        return {"ok": False, "reason": "too little text (image-only page?)", "chars": n}
    bad = sum(1 for c in chars if c == "\ufffd" or unicodedata.category(c) in ("Cc", "Co", "Cn"))
    letters = sum(1 for c in chars if c.isalpha())
    deva = sum(1 for c in chars if "\u0900" <= c <= "\u097f")
    q = {"chars": n, "bad_ratio": bad / n, "devanagari_ratio": deva / max(1, letters)}
    if q["bad_ratio"] > 0.02:
        return {"ok": False, "reason": "private-use/control/replacement characters (font mapping broken)", **q}
    if lang == "hi":
        q["matra_start_ratio"] = devanagari_matra_start_ratio(text)
        if q["devanagari_ratio"] < 0.5:
            return {"ok": False, "reason": "Hindi page but <50% Devanagari letters (legacy-font gibberish?)", **q}
        if q["matra_start_ratio"] > 0.015:
            return {"ok": False, "reason": f"{q['matra_start_ratio']:.1%} of Hindi words start with a vowel sign "
                                          "(legacy font mapping broken, e.g. 'वह' extracted as 'िह')", **q}
    return {"ok": True, "reason": "passes heuristics", **q}


# ----------------------------------------------------------------------------- building text
def _assemble(raw_words: list[tuple]) -> tuple[str, list[Word]]:
    """raw_words: (x0,y0,x1,y1,text,line_key,conf) in reading order -> canonical text + Word map."""
    parts: list[str] = []
    words: list[Word] = []
    pos = 0
    prev_line = None
    for x0, y0, x1, y1, t, line_key, conf in raw_words:
        t = unicodedata.normalize("NFKC", t).strip()
        if not t:
            continue
        if prev_line is not None:
            sep = "\n" if line_key != prev_line else " "
            parts.append(sep)
            pos += len(sep)
        parts.append(t)
        words.append(Word(pos, pos + len(t), (x0, y0, x1, y1), conf))
        pos += len(t)
        prev_line = line_key
    return "".join(parts), words


def open_pdf(path: str):
    try:
        return pymupdf.open(path)
    except Exception as e:  # unreadable / not a PDF / encrypted
        raise ExtractionError("open_pdf", f"cannot open file: {e}", str(path)) from e


def native_page(doc, page_no: int, lang: str, pdf_path: str = "") -> PageText:
    page = doc[page_no - 1]
    raw = [(w[0], w[1], w[2], w[3], w[4], (w[5], w[6]), None) for w in page.get_text("words", sort=True)]
    text, words = _assemble(raw)
    return PageText(pdf_path, page_no, "native", lang, text, words, text_quality(text, lang))


def tesseract_languages() -> list[str]:
    try:
        import pytesseract
        return pytesseract.get_languages(config="")
    except Exception:
        return []


def ocr_page(doc, page_no: int, lang: str, pdf_path: str = "", dpi: int = 300) -> PageText:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise ExtractionError("ocr_import", f"pytesseract/Pillow missing: {e}", pdf_path) from e
    tess_lang = {"en": "eng", "hi": "hin+eng"}.get(lang, "eng")
    available = tesseract_languages()
    missing = [l for l in tess_lang.split("+") if l not in available]
    if missing:
        raise ExtractionError(
            "ocr_language_data",
            f"Tesseract language data {missing} not installed (found: {available or 'tesseract not found'}). "
            "Install e.g. 'sudo apt install tesseract-ocr-hin'.", pdf_path)
    try:
        pix = doc[page_no - 1].get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        d = pytesseract.image_to_data(img, lang=tess_lang, config="--psm 6",
                                      output_type=pytesseract.Output.DICT)
    except Exception as e:
        raise ExtractionError("ocr_run", f"tesseract failed: {e}", pdf_path) from e
    scale = 72.0 / dpi
    raw = []
    for i, t in enumerate(d["text"]):
        if not t or not t.strip() or float(d["conf"][i]) < 0:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        raw.append((x * scale, y * scale, (x + w) * scale, (y + h) * scale, t,
                    (d["block_num"][i], d["par_num"][i], d["line_num"][i]), float(d["conf"][i])))
    text, words = _assemble(raw)
    return PageText(pdf_path, page_no, "ocr", lang, text, words, text_quality(text, lang))


def extract_page(pdf_path: str, page_no: int, lang: str = "en", mode: str = "auto") -> PageText:
    """mode: 'native' | 'ocr' | 'auto' (native first, OCR if the native text fails quality checks)."""
    doc = open_pdf(str(pdf_path))
    try:
        if not 1 <= page_no <= len(doc):
            raise ExtractionError("page_range", f"page {page_no} not in 1..{len(doc)}", str(pdf_path))
        attempts: list[dict] = []
        result: PageText | None = None
        if mode in ("native", "auto"):
            nat = native_page(doc, page_no, lang, str(pdf_path))
            attempts.append({"method": "native", "accepted": nat.quality["ok"], **nat.quality})
            if nat.quality["ok"] or mode == "native":
                result = nat
        if result is None:
            try:
                ocr = ocr_page(doc, page_no, lang, str(pdf_path))
                attempts.append({"method": "ocr", "accepted": ocr.quality["ok"], **ocr.quality})
                result = ocr
            except ExtractionError as e:
                attempts.append({"method": "ocr", "accepted": False, "error": str(e)})
                # keep the (bad) native text if we have any, so the user sees *something* + the reason
                if mode == "auto" and nat.text.strip():
                    result = nat
                    result.quality = {**nat.quality, "ok": False,
                                      "reason": nat.quality["reason"] + f"; OCR fallback failed: {e.message}"}
                else:
                    result = PageText(str(pdf_path), page_no, "none", lang, "", [], {"ok": False, "reason": str(e)})
        result.attempts = attempts
        return result
    finally:
        doc.close()


def extract_all_pages(pdf_path: str, lang: str = "en", mode: str = "auto") -> list[PageText]:
    doc = open_pdf(str(pdf_path))
    n = len(doc)
    doc.close()
    return [extract_page(pdf_path, p, lang, mode) for p in range(1, n + 1)]


# ----------------------------------------------------------------------------- source highlighting
def span_boxes(page: PageText, start: int, end: int) -> list[tuple]:
    """Bounding boxes (one merged rect per line) covering text[start:end]."""
    by_line: dict[float, list[tuple]] = {}
    for w in page.words:
        if w.end > start and w.start < end:
            key = round(w.bbox[1] / 4)  # words on one line share ~the same top
            by_line.setdefault(key, []).append(w.bbox)
    rects = []
    for boxes in by_line.values():
        rects.append((min(b[0] for b in boxes), min(b[1] for b in boxes),
                      max(b[2] for b in boxes), max(b[3] for b in boxes)))
    return rects


def render_page_png(pdf_path: str, page_no: int, rects: list[tuple] | None = None, dpi: int = 110) -> bytes:
    """Render one page; yellow-highlight `rects` (PDF points). Used by the UI for click-to-source."""
    doc = open_pdf(str(pdf_path))
    try:
        page = doc[page_no - 1]
        for r in rects or []:
            page.draw_rect(pymupdf.Rect(*r), color=(1, 0.6, 0), fill=(1, 1, 0), fill_opacity=0.35, width=0.8)
        return page.get_pixmap(dpi=dpi).tobytes("png")
    finally:
        doc.close()
