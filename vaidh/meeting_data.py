"""Task 4 - meeting span data + the (fixed) context rule used before AND after fine-tuning.

Model input for one span (single sequence, same for the initial and fine-tuned model):

    <left context>  [[ <speaker>: <span text> ]]  <right context>

* left  = up to LEFT_CHARS characters of the real transcript that precede the span
          (includes earlier turns and their '[M03] Name:' markers), cut at a word boundary;
* right = up to RIGHT_CHARS characters that follow it;
* both are read from the full transcript file (`source_file`) using the supplied offsets.
Why: the role of 'We will not send that letter.' depends on whether it answers a proposal
(DECISION) or states a personal undertaking (ACTION_ITEM) - only neighbours tell.

Never used as model input: label, origin, original_turn_id, split, source_sha256, span_id.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import config

LEFT_CHARS = 350
RIGHT_CHARS = 150
MEETING_DIR = config.DATA / "meetings"


def load_labels() -> list[str]:
    schema = json.loads((MEETING_DIR / "label_schema.json").read_text(encoding="utf-8"))
    labels = sorted(schema["labels"], key=lambda x: x["id"])
    assert [l["id"] for l in labels] == list(range(12))
    return [l["name"] for l in labels]


LABELS = None


def labels() -> list[str]:
    global LABELS
    if LABELS is None:
        LABELS = load_labels()
    return LABELS


def load_split(split: str) -> list[dict]:
    fname = {"train": "train.jsonl", "dev": "dev.jsonl", "public_eval": "public_eval.jsonl"}[split]
    with open(MEETING_DIR / fname, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_transcript(row: dict) -> str:
    return (config.PACK / row["source_file"]).read_text(encoding="utf-8")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def context_for(transcript: str, start: int, end: int) -> tuple[str, str]:
    left = transcript[max(0, start - LEFT_CHARS):start]
    if start - LEFT_CHARS > 0:  # drop a partial first word
        left = left.split(" ", 1)[-1] if " " in left else left
    right = transcript[end:end + RIGHT_CHARS]
    if end + RIGHT_CHARS < len(transcript) and " " in right:
        right = right.rsplit(" ", 1)[0]
    return _clean(left), _clean(right)


def format_input(left: str, speaker: str, span_text: str, right: str) -> str:
    return f"{left} [[ {speaker}: {_clean(span_text)} ]] {right}".strip()


@dataclass
class Example:
    meeting_id: str
    span_id: str
    turn_id: str
    text: str          # model input (context rule above)
    label_id: int | None  # gold label: used ONLY as the training target / for scoring
    span_text: str
    offset_start: int
    offset_end: int


def build_examples(rows: list[dict], with_labels: bool = True) -> list[Example]:
    lab2id = {n: i for i, n in enumerate(labels())}
    out = []
    for row in rows:
        tr = load_transcript(row)
        for s in row["spans"]:
            assert tr[s["offset_start"]:s["offset_end"]] == s["text"], (row["meeting_id"], s["span_id"])
            left, right = context_for(tr, s["offset_start"], s["offset_end"])
            out.append(Example(row["meeting_id"], s["span_id"], s["turn_id"],
                               format_input(left, s["speaker"], s["text"], right),
                               lab2id[s["label"]] if with_labels else None, s["text"],
                               s["offset_start"], s["offset_end"]))
    return out
