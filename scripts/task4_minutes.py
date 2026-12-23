"""Task 4 part 2: structured minutes for Client A from PREDICTED roles.

    python scripts/task4_minutes.py                 # needs the trained model (python scripts/train_meeting.py first)
    python scripts/task4_minutes.py --demo-gold     # DEMO ONLY: uses the supplied gold labels as if they were predictions
The meeting belongs to client A: output goes to artifacts/task4/matter-a/ and is stamped with the scope.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh import config
from vaidh.config import ARTIFACTS, PACK, MATTER_A
from vaidh.meeting_data import load_split
from vaidh.minutes import generate_minutes, render_markdown

ap = argparse.ArgumentParser(); ap.add_argument("--demo-gold", action="store_true"); ap.add_argument("--model-dir", default=None)
args = ap.parse_args()
row = next(r for r in load_split("public_eval") if r["source_file"].endswith("client_a_meeting.txt"))
transcript = (PACK / row["source_file"]).read_text(encoding="utf-8")
OUT = ARTIFACTS / "task4" / MATTER_A; OUT.mkdir(parents=True, exist_ok=True)

if args.demo_gold:
    print("!!! DEMO ONLY: gold labels are used in place of model predictions !!!")
    spans = [{**s, "role": s["label"]} for s in row["spans"]]; source = "gold_labels_demo"
else:
    from vaidh.meeting_model import MeetingRoleModel, ModelUnavailable
    try:
        model = MeetingRoleModel(Path(args.model_dir) if args.model_dir else None)
    except ModelUnavailable as e:
        sys.exit(f"MODEL UNAVAILABLE (step: load_meeting_model): {e}\nNo minutes were generated. Use --demo-gold only for a clearly-labelled demo.")
    preds = model.predict_meeting_row(row)             # labels are NOT read by the model
    spans = [{**s, "role": p["role"], "confidence": p["confidence"]} for s, p in zip(row["spans"], preds)]
    source = f"model:{model.dir}"
    agree = sum(s["role"] == s["label"] for s in spans)   # gold used here only to REPORT agreement
    print(f"role agreement with supplied labels on this meeting: {agree}/{len(spans)}")
    for s in spans:
        if s["role"] != s["label"]:
            print(f"  {s['span_id']} predicted {s['role']} (gold {s['label']}, conf {s['confidence']:.2f}): {s['text'][:70]}")
m = generate_minutes(row["meeting_id"], MATTER_A, transcript, spans, source)
(OUT / "minutes.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT / "minutes.md").write_text(render_markdown(m), encoding="utf-8")
print(render_markdown(m)[:1500], "\n...\nwritten to", OUT)
