#!/usr/bin/env python
"""Task 4 - fine-tune ONE compact pretrained encoder as a contextual 12-role span classifier.

Initial model  = pretrained encoder + a *randomly initialised* 12-way classification head
                 (seeded). It has seen no role labels, so its predictions are essentially
                 arbitrary; it is the honest 'before' point and is exactly the starting point
                 of fine-tuning (same seed => identical weights at step 0).
Fine-tuned     = same architecture / label map / spans / context rule, all weights updated.

Protocol (no peeking): learning rates are compared ONLY on dev macro-F1; public_eval is scored
once at the very end, for the initial model and for the chosen fine-tuned model.

    python scripts/train_meeting.py                         # full run (CPU: ~20-40 min per LR)
    python scripts/train_meeting.py --limit_meetings 6 --epochs 1 --lrs 5e-5   # 2-minute smoke test
"""
import argparse, json, random, shutil, sys, time, platform
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)
import transformers

from vaidh import config
from vaidh.meeting_data import build_examples, labels, load_split, LEFT_CHARS, RIGHT_CHARS

LABELS = labels()
L2I = {n: i for i, n in enumerate(LABELS)}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode(tok, examples, max_len):
    enc = tok([e.text for e in examples], truncation=True, max_length=max_len)
    feats = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
              "labels": examples[i].label_id} for i in range(len(examples))]
    truncated = sum(len(f["input_ids"]) >= max_len for f in feats)
    return feats, truncated


def make_model(name, seed):
    set_seed(seed)  # => identical random head every time this is called with the same seed
    return AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)


@torch.no_grad()
def predict_logits(model, feats, tok, device, bs=64):
    model.eval()
    coll = DataCollatorWithPadding(tok)
    out = []
    for i in range(0, len(feats), bs):
        batch = coll([{k: v for k, v in f.items() if k != "labels"} for f in feats[i:i + bs]])
        out.append(model(**{k: v.to(device) for k, v in batch.items()}).logits.float().cpu().numpy())
    return np.concatenate(out)


def score(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(LABELS))), zero_division=0)
    return {"macro_f1": float(f.mean()),            # equal average over all 12 roles; undefined F1 counts as 0
            "accuracy": float((np.array(y_true) == np.array(y_pred)).mean()),  # = micro-F1 for single-label
            "per_class": [{"label": LABELS[i], "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                           "support": int(s[i]), "predicted": int((np.array(y_pred) == i).sum())} for i in range(len(LABELS))],
            "confusion_matrix_rows_gold_cols_pred": confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist()}


def write_predictions(path, examples, logits):
    probs = torch.softmax(torch.tensor(logits), -1).numpy()
    with open(path, "w", encoding="utf-8") as f:
        for e, p in zip(examples, probs):
            f.write(json.dumps({"meeting_id": e.meeting_id, "span_id": e.span_id, "turn_id": e.turn_id,
                                "gold": LABELS[e.label_id], "pred": LABELS[int(p.argmax())],
                                "confidence": float(p.max()), "text": e.span_text}, ensure_ascii=False) + "\n")


def train_one(args, lr, train_f, dev_f, dev_y, tok, device, run_dir, log):
    model = make_model(args.model, args.seed).to(device)
    counts = np.bincount([f["labels"] for f in train_f], minlength=len(LABELS)).astype(float)
    w = (counts.sum() / (len(LABELS) * np.maximum(counts, 1))) ** 0.5   # sqrt-inverse-frequency class weights
    w = torch.tensor(w / w.mean(), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = args.epochs * ((len(train_f) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    coll = DataCollatorWithPadding(tok)
    best, best_ep, bad = -1.0, -1, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        g = torch.Generator().manual_seed(args.seed + ep)
        loader = DataLoader(train_f, batch_size=args.batch, shuffle=True, collate_fn=coll, generator=g)
        t0, tot, n = time.time(), 0.0, 0
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item(); n += 1
            if step % 50 == 0:
                print(f"  lr={lr} ep={ep} step={step} loss={tot / n:.4f}", flush=True)
        dev_logits = predict_logits(model, dev_f, tok, device)
        m = score(dev_y, dev_logits.argmax(1))
        rec = {"lr": lr, "epoch": ep, "train_loss": tot / n, "dev_macro_f1": m["macro_f1"],
               "dev_accuracy": m["accuracy"], "seconds": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if m["macro_f1"] > best:
            best, best_ep, bad = m["macro_f1"], ep, 0
            model.save_pretrained(run_dir); tok.save_pretrained(run_dir)
        else:
            bad += 1
            if bad >= args.patience:
                print("  early stop"); break
    del model
    return best, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased",
                    help="any compact HF encoder, e.g. distilbert-base-uncased | microsoft/MiniLM-L12-H384-uncased | roberta-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lrs", default="3e-5,6e-5", help="comma list; chosen ONLY by dev macro-F1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit_meetings", type=int, default=0, help="smoke test: use only N train meetings")
    ap.add_argument("--out", default=str(config.ARTIFACTS / "meeting"))
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print("device:", device)
    tok = AutoTokenizer.from_pretrained(args.model)

    train_rows = load_split("train")
    if args.limit_meetings:
        train_rows = train_rows[:args.limit_meetings]
    tr, dv, pe = (build_examples(train_rows), build_examples(load_split("dev")),
                  build_examples(load_split("public_eval")))
    # hard leakage guards
    ids = lambda ex: {e.meeting_id for e in ex}
    assert not (ids(tr) & ids(dv)) and not (ids(tr) & ids(pe)) and not (ids(dv) & ids(pe)), "meeting in two splits"
    assert not any("client_a_meeting" in r["source_file"] for r in train_rows + load_split("dev")), "client A meeting in train/dev"
    tr_f, t1 = encode(tok, tr, args.max_len); dv_f, t2 = encode(tok, dv, args.max_len); pe_f, t3 = encode(tok, pe, args.max_len)
    print(f"train {len(tr_f)} dev {len(dv_f)} public_eval {len(pe_f)} spans; truncated at {args.max_len}: {t1}/{t2}/{t3}")
    dv_y, pe_y = [e.label_id for e in dv], [e.label_id for e in pe]

    # ---------------- initial model (random 12-way head), logged on dev only until the very end
    init = make_model(args.model, args.seed).to(device)
    init_dev = predict_logits(init, dv_f, tok, device)
    init_pe = predict_logits(init, pe_f, tok, device)       # stored now, *reported* with the final table
    del init

    # ---------------- fine-tune: LR picked on dev macro-F1 only
    results = {}
    with open(out / "training_log.jsonl", "w", encoding="utf-8") as log:
        for lr in [float(x) for x in args.lrs.split(",")]:
            run_dir = out / "runs" / f"lr_{lr:g}"
            best, ep = train_one(args, lr, tr_f, dv_f, dv_y, tok, device, run_dir, log)
            results[lr] = {"dev_macro_f1": best, "best_epoch": ep, "dir": str(run_dir)}
    best_lr = max(results, key=lambda k: results[k]["dev_macro_f1"])
    final = out / "model"
    shutil.rmtree(final, ignore_errors=True); shutil.copytree(results[best_lr]["dir"], final)
    print("chosen lr (by dev):", best_lr, results[best_lr])

    # ---------------- single public_eval pass for both models
    model = AutoModelForSequenceClassification.from_pretrained(final).to(device)
    ft_dev = predict_logits(model, dv_f, tok, device)
    ft_pe = predict_logits(model, pe_f, tok, device)
    report = {
        "labels": LABELS, "context_rule": {"left_chars": LEFT_CHARS, "right_chars": RIGHT_CHARS, "format": "left [[ speaker: span ]] right"},
        "architecture": args.model, "chosen_lr": best_lr, "lr_search_on_dev": {str(k): v for k, v in results.items()},
        "n_spans": {"train": len(tr), "dev": len(dv), "public_eval": len(pe)},
        "initial_random_head": {"dev": score(dv_y, init_dev.argmax(1)), "public_eval": score(pe_y, init_pe.argmax(1))},
        "fine_tuned": {"dev": score(dv_y, ft_dev.argmax(1)), "public_eval": score(pe_y, ft_pe.argmax(1))},
        "run": {"args": vars(args), "device": str(device), "torch": torch.__version__, "transformers": transformers.__version__,
                "python": platform.python_version(), "machine": platform.platform()},
    }
    (out / "meeting_eval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    write_predictions(out / "predictions_initial_public_eval.jsonl", pe, init_pe)
    write_predictions(out / "predictions_finetuned_public_eval.jsonl", pe, ft_pe)
    write_predictions(out / "predictions_finetuned_dev.jsonl", dv, ft_dev)
    (out / "model" / "meeting_meta.json").write_text(json.dumps(
        {"labels": LABELS, "left_chars": LEFT_CHARS, "right_chars": RIGHT_CHARS, "max_len": args.max_len}), encoding="utf-8")
    for name in ("initial_random_head", "fine_tuned"):
        m = report[name]["public_eval"]
        print(f"\n{name}: public_eval macro-F1={m['macro_f1']:.4f} accuracy={m['accuracy']:.4f}")
        for c in m["per_class"]:
            print(f"   {c['label']:<21} P={c['precision']:.2f} R={c['recall']:.2f} F1={c['f1']:.2f} n={c['support']}")


if __name__ == "__main__":
    main()
