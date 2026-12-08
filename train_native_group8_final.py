#!/usr/bin/env python3
# =============================================================================
# Group 8 - Native Odia training (DTSC422 project component)
# Task: Sentiment Analysis (binary: negative / positive)
#
# Protocol (from the "Native Odia Training" slide):
#   * Fine-tune a FRESH copy of the pretrained model (ai4bharat/IndicBERTv2-MLM-only)
#     on the Native Odia TRAINING file only. No earlier fine-tuned/saved model,
#     no benchmark (IndiSentiment140) data.
#   * The validation split is carved out of the training file only.
#   * The Native Odia TEST file is unchanged and is used only AFTER all training
#     and model selection are finished. Test labels are never used for model
#     selection, early stopping or thresholds (prediction = plain argmax).
#
# How this script enforces that, in order:
#   1. Read train file. Read test file for ids/texts only (overlap check, no labels).
#   2. Split train -> train / val (stratified, fixed seed).
#   3. For each training seed: fine-tune from the pretrained weights, keep the epoch
#      with the best VALIDATION accuracy.
#   4. Pick the final seed by validation accuracy (ties: lower val loss, then lower seed).
#   5. Only now read the test labels and evaluate. All seeds are reported; the
#      headline number is the seed chosen in step 4.
#
# Usage:
#   python train_native_group8.py --train <native_train.jsonl> --test <native_test.jsonl>
# Quick check (about a minute on a GPU):
#   python train_native_group8.py --train ... --test ... --seeds 42 --epochs 1 --out runs/native_smoke
# =============================================================================

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    get_linear_schedule_with_warmup, set_seed,
)

GROUP = 8
TASK = "Sentiment Analysis (binary: negative / positive)"
LABELS = {"negative": 0, "positive": 1}
ID2NAME = {v: k for k, v in LABELS.items()}

# ---- command line ------------------------------------------------------------
# Defaults match the task 1 (benchmark) run so the two tasks are a fair comparison.
p = argparse.ArgumentParser()
p.add_argument("--train", required=True, help="Native Odia TRAINING file (.jsonl)")
p.add_argument("--test", required=True, help="Native Odia TEST file (.jsonl), unchanged")
p.add_argument("--model", default="ai4bharat/IndicBERTv2-MLM-only",
               help="Hub id of the PRETRAINED model (or a local copy of the pretrained, not fine-tuned, model)")
p.add_argument("--out", default="runs/native_task1_settings")
p.add_argument("--seeds", type=int, nargs="+", default=[42],            # task 1: one seed, 42   (was 42-46)
               help="training seeds (classifier-head init + data order)")
p.add_argument("--split_seed", type=int, default=42, help="seed for the train/val split")
p.add_argument("--val_frac", type=float, default=0.15)
p.add_argument("--epochs", type=int, default=3)                         # task 1: 3              (was 8)
p.add_argument("--batch", type=int, default=32)                         # task 1: 32             (was 16)
p.add_argument("--lr", type=float, default=3e-5)                        # task 1: 3e-5           (was 2e-5)
p.add_argument("--warmup", type=float, default=0.06, help="warmup ratio")  # task 1: 0.06        (was 0.10)
p.add_argument("--wd", type=float, default=0.01, help="weight decay")   # same as task 1
p.add_argument("--max_len", type=int, default=128)                      # same as task 1
p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16", # task 1: bf16 on the A4500 (was fp32)
               help="bf16 matches task 1 on an Ampere or newer GPU")
p.add_argument("--drop_shared_comments", action="store_true",
               help="drop TRAIN rows whose source comment (id without the -sNNN suffix) also appears in the test file")
p.add_argument("--include_text", action="store_true",
               help="include the raw text in the predictions CSVs (default: ids only, so no class data is republished)")
p.add_argument("--keep_all_models", action="store_true", help="keep the saved model of every seed, not just the selected one")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"torch {torch.__version__} | transformers {transformers.__version__} | device: {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
if device.type == "cpu":
    print("WARNING: no GPU found. This will work but is slow.")

# ---- helpers ---------------------------------------------------------------
# Identical cleaning to the benchmark pipeline (strip URLs and @mentions, collapse spaces).
url_re, mention_re, space_re = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+"), re.compile(r"\s+")


def clean(t):
    return space_re.sub(" ", mention_re.sub(" ", url_re.sub(" ", str(t)))).strip()


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def comment_key(row_id):
    """yt-00000568-s001 -> yt-00000568 (the comment the sentence came from)."""
    return re.sub(r"-s\d+$", "", str(row_id))


def label_dist(y):
    c = Counter(int(v) for v in y)
    return {ID2NAME[k]: c.get(k, 0) for k in sorted(ID2NAME)}


def to_y(rows, where):
    labels = [str(r["label"]).strip().lower() for r in rows]
    bad = sorted(set(labels) - set(LABELS))
    if bad:
        sys.exit(f"{where}: unexpected labels {bad}; expected only {sorted(LABELS)} (the model is binary).")
    return np.array([LABELS[l] for l in labels])


def check_fresh_model(name):
    """Refuse a local directory that already holds a fine-tuned classifier."""
    if os.path.isdir(name):
        cfg_path = os.path.join(name, "config.json")
        if not os.path.exists(cfg_path):
            sys.exit(f"--model {name}: no config.json inside; expected a pretrained model folder.")
        archs = json.load(open(cfg_path)).get("architectures") or []
        if any(a.endswith("ForSequenceClassification") for a in archs):
            sys.exit(f"--model {name} is already a fine-tuned classifier ({archs}). The protocol forbids using "
                     f"earlier fine-tuned/saved models: pass the pretrained model (default: the Hub id).")


def encode(tok, texts, labels):
    enc = tok(list(texts), truncation=True, max_length=args.max_len)
    keys = list(enc.keys())
    return [{**{k: enc[k][i] for k in keys}, "labels": int(labels[i])} for i in range(len(texts))]


def make_collate(tok):
    def collate(items):
        labels = torch.tensor([it["labels"] for it in items])
        batch = tok.pad([{k: v for k, v in it.items() if k != "labels"} for it in items], return_tensors="pt")
        batch["labels"] = labels
        return batch
    return collate


def autocast():
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(args.precision == "bf16"))


@torch.no_grad()
def predict(model, tok, items):
    """Return (class probabilities, mean loss) for a list of encoded items."""
    model.eval()
    loader = DataLoader(items, batch_size=64, shuffle=False, collate_fn=make_collate(tok))
    probs, loss_sum = [], 0.0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with autocast():
            out = model(**b)
        loss_sum += out.loss.item() * b["labels"].size(0)
        probs.append(torch.softmax(out.logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probs), loss_sum / len(items)


def bootstrap_ci(y_true, y_pred, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    correct = (y_true == y_pred).astype(float)
    accs = np.array([correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]) * 100
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def metrics_from_probs(y, probs):
    pred = probs.argmax(axis=1)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    lo, hi = bootstrap_ci(y, pred)
    return {
        "accuracy_pct": round(accuracy_score(y, pred) * 100, 2),
        "accuracy_95ci_pct": [round(lo, 2), round(hi, 2)],
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "f1_positive": round(f1_score(y, pred, pos_label=1), 4),
        "precision_positive": round(precision_score(y, pred, pos_label=1, zero_division=0), 4),
        "recall_positive": round(recall_score(y, pred, pos_label=1, zero_division=0), 4),
        "majority_class_baseline_pct": round(max(y.mean(), 1 - y.mean()) * 100, 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }, pred


# ---- step 1: read data (test: ids/texts only) -------------------------------
check_fresh_model(args.model)

train_rows = load_jsonl(args.train)
test_view = [{"id": r["id"], "text": r["text"], "url": r.get("url")} for r in load_jsonl(args.test)]  # NO labels kept
for r in train_rows:
    r["text_clean"] = clean(r["text"])
train_rows = [r for r in train_rows if r["text_clean"]]
y_all = to_y(train_rows, "train file")
print(f"Train file: {len(train_rows)} rows {label_dist(y_all)} | test file: {len(test_view)} rows (labels not read yet)")

# overlap checks between train and test (ids / texts only)
test_ids = {r["id"] for r in test_view}
test_texts = {clean(r["text"]) for r in test_view}
id_overlap = sum(1 for r in train_rows if r["id"] in test_ids)
text_overlap = sum(1 for r in train_rows if r["text_clean"] in test_texts)
if id_overlap or text_overlap:
    sys.exit(f"STOP: train and test overlap exactly (ids: {id_overlap}, texts: {text_overlap}). "
             f"Tell the course staff; do not train on test rows.")
test_comments = {comment_key(r["id"]) for r in test_view}
shared_comment_idx = [i for i, r in enumerate(train_rows) if comment_key(r["id"]) in test_comments]
train_urls, test_urls = {r.get("url") for r in train_rows}, {r["url"] for r in test_view}
shared_videos = train_urls & test_urls
print(f"Exact id/text overlap train-test: 0 | train rows sharing a source comment with a test row: "
      f"{len(shared_comment_idx)} | videos in both: {len(shared_videos)} of {len(test_urls)} test videos")

dropped_ids = []
if args.drop_shared_comments and shared_comment_idx:
    dropped_ids = [train_rows[i]["id"] for i in shared_comment_idx]
    keep = [i for i in range(len(train_rows)) if i not in set(shared_comment_idx)]
    train_rows = [train_rows[i] for i in keep]
    y_all = y_all[keep]
    print(f"--drop_shared_comments: dropped {len(dropped_ids)} train rows")

# ---- step 2: validation split from the TRAIN file only ----------------------
idx = np.arange(len(train_rows))
tr_idx, va_idx = train_test_split(idx, test_size=args.val_frac, stratify=y_all, random_state=args.split_seed)
tr_idx, va_idx = np.sort(tr_idx), np.sort(va_idx)
tr_texts = [train_rows[i]["text_clean"] for i in tr_idx]
va_texts = [train_rows[i]["text_clean"] for i in va_idx]
tr_y, va_y = y_all[tr_idx], y_all[va_idx]
print(f"Split (seed {args.split_seed}): train {len(tr_y)} {label_dist(tr_y)} | val {len(va_y)} {label_dist(va_y)}")

tok = AutoTokenizer.from_pretrained(args.model)
tr_items, va_items = encode(tok, tr_texts, tr_y), encode(tok, va_texts, va_y)

# ---- step 3: fine-tune one fresh model per seed -----------------------------
per_seed = []
model_commit = None
for seed in args.seeds:
    t0 = time.time()
    print("\n" + "-" * 70 + f"\nSEED {seed}: loading fresh pretrained weights from {args.model}")
    set_seed(seed)  # before from_pretrained so the new classifier head is seeded too
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model_commit = model_commit or getattr(model.config, "_commit_hash", None)
    model.to(device)

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(tr_items, batch_size=args.batch, shuffle=True, generator=gen, collate_fn=make_collate(tok))
    total_steps = len(loader) * args.epochs
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p_ for n, p_ in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": args.wd},
        {"params": [p_ for n, p_ in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    history, best = [], {"val_acc": -1.0}
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            with autocast():
                out = model(**b)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            loss_sum += out.loss.item() * b["labels"].size(0)
            n += b["labels"].size(0)
        vprobs, vloss = predict(model, tok, va_items)
        vacc = float(accuracy_score(va_y, vprobs.argmax(1)))
        vf1 = float(f1_score(va_y, vprobs.argmax(1), average="macro"))
        history.append({"epoch": epoch, "train_loss": round(loss_sum / n, 4), "val_loss": round(vloss, 4),
                        "val_accuracy": round(vacc, 4), "val_macro_f1": round(vf1, 4)})
        print(f"  epoch {epoch}/{args.epochs}  train_loss {loss_sum / n:.4f}  val_loss {vloss:.4f}  val_acc {vacc:.4f}")
        if vacc > best["val_acc"]:  # strictly greater: ties keep the earlier epoch
            best = {"val_acc": vacc, "val_loss": vloss, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    seed_dir = os.path.join(args.out, f"seed_{seed}")
    model.save_pretrained(os.path.join(seed_dir, "model"))
    tok.save_pretrained(os.path.join(seed_dir, "model"))
    per_seed.append({"seed": seed, "best_epoch": best["epoch"], "val_accuracy": round(best["val_acc"], 4),
                     "val_loss": round(best["val_loss"], 4), "history": history})
    print(f"SEED {seed}: best epoch {best['epoch']} (val_acc {best['val_acc']:.4f}) | {time.time() - t0:.0f}s")
    del model, opt, sched, best
    if device.type == "cuda":
        torch.cuda.empty_cache()

# ---- step 4: choose the final seed by VALIDATION only -------------------------
selected = sorted(per_seed, key=lambda r: (-r["val_accuracy"], r["val_loss"], r["seed"]))[0]["seed"]
print(f"\nSelected seed (by validation accuracy, then val loss, then lower seed): {selected}")

# ---- step 5: test labels are read for the first time here -------------------
test_rows = load_jsonl(args.test)
test_rows = [r for r in test_rows if clean(r["text"])]
te_y = to_y(test_rows, "test file")
te_ids = [r["id"] for r in test_rows]
te_items = encode(tok, [clean(r["text"]) for r in test_rows], te_y)
print(f"Test: {len(te_y)} rows {label_dist(te_y)}")

all_probs = {}
for rec in per_seed:
    m = AutoModelForSequenceClassification.from_pretrained(os.path.join(args.out, f"seed_{rec['seed']}", "model")).to(device)
    probs, _ = predict(m, tok, te_items)
    all_probs[rec["seed"]] = probs
    rec["test"], _ = metrics_from_probs(te_y, probs)
    print(f"  seed {rec['seed']}: val_acc {rec['val_accuracy']:.4f} | test_acc {rec['test']['accuracy_pct']:.2f}%"
          + ("   <- selected" if rec["seed"] == selected else ""))
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()

sel = next(r for r in per_seed if r["seed"] == selected)
seed_accs = np.array([r["test"]["accuracy_pct"] for r in per_seed])

# ---- outputs ---------------------------------------------------------------
final_dir = os.path.join(args.out, "final_model")
if os.path.exists(final_dir):
    shutil.rmtree(final_dir)
shutil.copytree(os.path.join(args.out, f"seed_{selected}", "model"), final_dir)
if not args.keep_all_models:
    for rec in per_seed:
        shutil.rmtree(os.path.join(args.out, f"seed_{rec['seed']}"), ignore_errors=True)

sel_probs = all_probs[selected]
pred_df = pd.DataFrame({"id": te_ids, "gold_label": [ID2NAME[v] for v in te_y],
                        "predicted_label": [ID2NAME[v] for v in sel_probs.argmax(1)],
                        "prob_positive": sel_probs[:, 1].round(4), "correct": sel_probs.argmax(1) == te_y})
wide = pd.DataFrame({"id": te_ids, "gold_label": [ID2NAME[v] for v in te_y]})
for s, pr in all_probs.items():
    wide[f"pred_seed_{s}"] = [ID2NAME[v] for v in pr.argmax(1)]
if args.include_text:
    texts = [r["text"] for r in test_rows]
    pred_df.insert(1, "text", texts)
    wide.insert(1, "text", texts)
pred_df.to_csv(os.path.join(args.out, "test_predictions_selected.csv"), index=False)
wide.to_csv(os.path.join(args.out, "test_predictions_all_seeds.csv"), index=False)

with open(os.path.join(args.out, "split_ids.json"), "w") as f:
    json.dump({"split_seed": args.split_seed,
               "train_ids": [train_rows[i]["id"] for i in tr_idx],
               "val_ids": [train_rows[i]["id"] for i in va_idx],
               "dropped_shared_comment_train_ids": dropped_ids}, f, indent=1)

results = {
    "group": GROUP,
    "task": TASK,
    "model": args.model,
    "model_commit": model_commit,
    "protocol": "fresh pretrained weights; native train file only; val split from train only; test read only after "
                "training and seed selection; no benchmark data; prediction = argmax (no threshold tuning)",
    "settings": {"batch_size": args.batch, "learning_rate": args.lr, "epochs": args.epochs, "warmup_ratio": args.warmup,
                 "weight_decay": args.wd, "max_len": args.max_len, "precision": args.precision,
                 "optimizer": "AdamW", "schedule": "linear with warmup", "grad_clip": 1.0,
                 "seeds": args.seeds, "split_seed": args.split_seed, "val_frac": args.val_frac,
                 "epoch_selection": "best validation accuracy (ties: earlier epoch)",
                 "seed_selection": "best validation accuracy (ties: lower val loss, then lower seed)"},
    "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    "data": {
        "train_file": os.path.basename(args.train), "test_file": os.path.basename(args.test),
        "train_file_rows_used": len(train_rows),
        "train_rows": int(len(tr_y)), "train_labels": label_dist(tr_y),
        "val_rows": int(len(va_y)), "val_labels": label_dist(va_y),
        "test_rows": int(len(te_y)), "test_labels": label_dist(te_y),
        "cleaning": "strip URLs and @mentions, collapse whitespace (same as the benchmark pipeline)",
    },
    "overlap_checks": {
        "exact_id_or_text_overlap_train_test": 0,
        "train_rows_sharing_a_source_comment_with_test": len(shared_comment_idx),
        "dropped_shared_comment_rows": len(dropped_ids),
        "videos_in_both_train_and_test": len(shared_videos),
        "test_videos_total": len(test_urls),
    },
    "per_seed": per_seed,
    "selected_seed": selected,
    "test": sel["test"],
    "test_accuracy_across_seeds_pct": {"mean": round(float(seed_accs.mean()), 2),
                                       "std": round(float(seed_accs.std(ddof=1)), 2) if len(seed_accs) > 1 else None,
                                       "min": float(seed_accs.min()), "max": float(seed_accs.max())},
}
with open(os.path.join(args.out, "results.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

d, s, t = results["data"], results["settings"], sel["test"]
md = [
    f"# Native Odia training - Group {GROUP} - {TASK}",
    "",
    "| Item | Value |", "|---|---|",
    f"| Model | `{args.model}` (fresh pretrained weights; commit `{model_commit}`) |",
    f"| Group / task | {GROUP} / {TASK} |",
    f"| Batch size / learning rate / epochs | {s['batch_size']} / {s['learning_rate']} / {s['epochs']} (best epoch chosen on validation) |",
    f"| Warmup / weight decay / max length / precision | {s['warmup_ratio']} / {s['weight_decay']} / {s['max_len']} / {s['precision']} |",
    f"| Training seeds / split seed | {s['seeds']} / {s['split_seed']} |",
    f"| Train | {d['train_rows']} rows: {d['train_labels']} |",
    f"| Validation (from the train file) | {d['val_rows']} rows: {d['val_labels']} |",
    f"| Test (unchanged) | {d['test_rows']} rows: {d['test_labels']} |",
    f"| Selected seed (by validation accuracy) | {selected} (val acc {sel['val_accuracy']:.4f}, best epoch {sel['best_epoch']}) |",
    f"| **Test accuracy (selected seed)** | **{t['accuracy_pct']:.2f}%** (95% CI {t['accuracy_95ci_pct'][0]}-{t['accuracy_95ci_pct'][1]}) |",
    f"| Test macro-F1 / F1 positive | {t['macro_f1']} / {t['f1_positive']} |",
    f"| Majority-class baseline on test | {t['majority_class_baseline_pct']}% |",
    f"| Test accuracy across all seeds | mean {results['test_accuracy_across_seeds_pct']['mean']}%, "
    f"std {results['test_accuracy_across_seeds_pct']['std']}, range {results['test_accuracy_across_seeds_pct']['min']}-{results['test_accuracy_across_seeds_pct']['max']}% |",
    "",
    "## Per seed", "", "| Seed | Best epoch | Val acc | Test acc |", "|---|---|---|---|",
] + [f"| {r['seed']}{' (selected)' if r['seed'] == selected else ''} | {r['best_epoch']} | {r['val_accuracy']:.4f} | {r['test']['accuracy_pct']:.2f}% |"
     for r in per_seed] + [
    "",
    "## Data notes", "",
    f"- Train rows sharing a source comment (same comment id, different sentence) with a test row: {len(shared_comment_idx)}"
    f" (dropped: {len(dropped_ids)}).",
    f"- {len(shared_videos)} of the {len(test_urls)} test videos also appear in the training file.",
    "- Exact id/text overlap between train and test: none (the script stops if any is found).",
]
with open(os.path.join(args.out, "results.md"), "w") as f:
    f.write("\n".join(md) + "\n")

print("\n" + "=" * 66)
print(f"FINAL (seed {selected}, chosen on validation): test accuracy {t['accuracy_pct']:.2f}%  "
      f"95% CI {t['accuracy_95ci_pct']}  majority baseline {t['majority_class_baseline_pct']}%")
print(f"All seeds: mean {seed_accs.mean():.2f}%  range {seed_accs.min():.2f}-{seed_accs.max():.2f}%")
print("Wrote results.json, results.md, test_predictions_*.csv, split_ids.json, final_model/ to", args.out)
print("=" * 66)
