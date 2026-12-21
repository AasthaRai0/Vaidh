"""Verify the AI-drafted labels yourself. For each unchecked row you see the question, the exact passage and the
proposed label + reason. Read the passage (and, if unsure, its source around the offsets) and decide:

    k = keep (label is right)     f = flip the label (1<->0)     d = drop the row
    s = skip for now              q = save and quit              m = show more of the passage

Progress is saved after every decision. `--questions T1,T2` limits the session. `--recheck` revisits checked rows.
"""
import argparse, datetime, json, sys, textwrap
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh import config
from vaidh.rerank import load_rows, save_rows, validate_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default=""); ap.add_argument("--recheck", action="store_true")
args = ap.parse_args()
path = config.CHECKED / "reranker_pairs.jsonl"
rows = load_rows(path)
only = set(filter(None, args.questions.split(",")))
todo = [r for r in rows if (args.recheck or not r.get("checked")) and (not only or r["question_id"] in only)]
print(f"{len(todo)} rows to review ({sum(bool(r.get('checked')) for r in rows)}/{len(rows)} already checked)\n")
for n, r in enumerate(todo, 1):
    full = False
    while True:
        print("=" * 100)
        print(f"[{n}/{len(todo)}] {r['question_id']} ({r['split']}, {r['document_id']} chars {r['offset_start']}-{r['offset_end']})")
        print("QUESTION:", r["question"])
        print(f"PROPOSED LABEL: {r['label']} ({'RELEVANT' if r['label'] else 'IRRELEVANT' + (' / ' + r['negative_type'] + ' negative' if r.get('negative_type') else '')})")
        print("REASON:", r["reason"])
        print("PASSAGE:\n" + textwrap.fill(" ".join(r["passage"].split())[: (None if full else 700)], 100))
        a = input("\n[k]eep / [f]lip / [d]rop / [s]kip / [m]ore / [q]uit > ").strip().lower()
        if a == "m": full = True; continue
        break
    if a == "q": break
    if a == "s" or a == "": continue
    if a == "k": r.update(checked=True, review_action="kept")
    elif a == "f":
        r["label"] = 1 - r["label"]; r["negative_type"] = None if r["label"] else "hard"
        r["reason"] = "(label flipped by reviewer) " + r["reason"]; r.update(checked=True, review_action="flipped")
    elif a == "d": r["review_action"] = "dropped"
    else: print("unknown key, skipping"); continue
    r["checked_at"] = datetime.datetime.now().isoformat(timespec="seconds"); r["labelled_by"] = "ai_suggested+human_checked"
    save_rows(path, [x for x in rows if x.get("review_action") != "dropped"])
rows = [x for x in rows if x.get("review_action") != "dropped"]
save_rows(path, rows)
print(json.dumps(validate_dataset(rows), indent=1))
