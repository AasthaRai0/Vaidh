"""Load the fine-tuned meeting role model inside the app (CPU is fine for ~300 spans)."""
from __future__ import annotations

import json
from pathlib import Path

from . import config
from .meeting_data import build_examples, Example


class ModelUnavailable(Exception):
    """Raised with an actionable message (Task 5: 'model unavailable' failure path)."""


class MeetingRoleModel:
    def __init__(self, model_dir: Path | None = None):
        self.dir = Path(model_dir or config.ARTIFACTS / "meeting" / "model")
        if not (self.dir / "config.json").exists():
            raise ModelUnavailable(
                f"Meeting model not found at {self.dir}. Run `python scripts/train_meeting.py` first "
                "(or copy the trained 'model' folder here).")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._torch = torch
            self.tok = AutoTokenizer.from_pretrained(self.dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.dir).eval()
        except Exception as e:  # corrupted weights, missing torch, ...
            raise ModelUnavailable(f"Meeting model failed to load from {self.dir}: {e}") from e
        meta = json.loads((self.dir / "meeting_meta.json").read_text(encoding="utf-8"))
        self.labels, self.max_len = meta["labels"], meta["max_len"]

    def predict(self, examples: list[Example], bs: int = 32) -> list[dict]:
        torch, out = self._torch, []
        with torch.no_grad():
            for i in range(0, len(examples), bs):
                b = examples[i:i + bs]
                enc = self.tok([e.text for e in b], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt")
                probs = torch.softmax(self.model(**enc).logits, -1)
                for e, p in zip(b, probs):
                    k = int(p.argmax())
                    out.append({"span_id": e.span_id, "turn_id": e.turn_id, "role": self.labels[k],
                                "confidence": float(p[k]),
                                "scores": {self.labels[j]: float(p[j]) for j in range(len(self.labels))}})
        return out

    def predict_meeting_row(self, row: dict) -> list[dict]:
        """row = one line of public_eval.jsonl. Uses the supplied span boundaries; labels are NOT read."""
        ex = build_examples([row], with_labels=False)
        preds = self.predict(ex)
        return [{**p, "text": e.span_text, "offset_start": e.offset_start, "offset_end": e.offset_end,
                 "speaker": s["speaker"]} for p, e, s in zip(preds, ex, row["spans"])]
