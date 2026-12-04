#!/usr/bin/env python
"""
protocol_b_ft.py - Protocol B (leave-one-hurricane-out) for the FINE-TUNED siamese model.

Same protocol as scripts/baseline_loeo.py, so the numbers go in the same table:
  * pool the crops of train_bal AND test (cache), drop crops with black no-data and un-classified rows
  * for each held-out hurricane (matthew, michael, harvey):
        train on the crops of the other events (variant "hurricanes": the other two hurricanes only,
        variant "all": every other event), class-balanced sampling (alpha=1) = class_weight="balanced"
        evaluate on the held-out hurricane's test-split crops only
  * metric: macro-F1 of the raw argmax (no prior correction: the target prior is unknown for a new event),
    per-class F1, confusion matrix, and the macro-F1 of a majority-class predictor for reference.

One model config (default: the DINOv2-S finalist c6dfc61b, read from the autosearch runs).
Resumable: every finished (held-out, variant, seed) writes <out>/runs/<name>.json and is skipped on restart.

Example (Kaggle, GPU)
  python scripts/protocol_b_ft.py --cache $CACHE --search results/search --id c6dfc61b \
      --out /kaggle/working/pb --tag protocol_b_ft --steps 3000 --hours 3 --repo /kaggle/working/repo
"""
import argparse
import copy
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from finetune_siamese import load_split  # noqa: E402
from train_full_v2 import fit, macro, predict_rows, sync  # noqa: E402

HURR = ["hurricane-matthew", "hurricane-michael", "hurricane-harvey"]
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
# reference numbers from the README (frozen DINOv2 + logistic regression, single run) and the in-event oracle
REF_FROZEN = {"hurricanes": [0.288, 0.264, 0.191], "all": [0.264, 0.284, 0.259]}
REF_ORACLE = [0.534, 0.357, 0.504]


def majority_macro_f1(y):
    """macro-F1 of always predicting the most frequent class of y."""
    c = np.bincount(y, minlength=4)
    k = int(c.argmax())
    p, r = c[k] / len(y), 1.0
    return (2 * p * r / (p + r)) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--search", required=True, help="autosearch output with runs/<id>_e8_f0_fr100.json")
    ap.add_argument("--id", default="c6dfc61b", help="config id of the model to fine-tune")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="protocol_b_ft")
    ap.add_argument("--variants", nargs="+", default=["hurricanes", "all"], choices=["hurricanes", "all"])
    ap.add_argument("--held", nargs="+", default=HURR)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--alpha", type=float, default=1.0, help="1 = fully class-balanced sampling")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--remote", default="github.com/D3EX/xbd-damage-assessment.git")
    args = ap.parse_args()

    t_start = time.time()
    deadline = t_start + args.hours * 3600 - 8 * 60
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.out}/runs", exist_ok=True)
    os.makedirs(f"{args.out}/probs", exist_ok=True)
    cfg = json.load(open(f"{args.search}/runs/{args.id}_e8_f0_fr100.json"))["cfg"]
    print(f"model {args.id}: {cfg['fam']} s{cfg['size']} | steps {args.steps} | alpha {args.alpha}", flush=True)

    # pooled crops of train_bal + test (the same rows baseline_loeo.py uses)
    a_pre, a_post, a_y, _, a_ev = load_split(args.cache, "train_bal")
    b_pre, b_post, b_y, _, b_ev = load_split(args.cache, "test")
    P, Q = torch.cat([a_pre, b_pre]), torch.cat([a_post, b_post])
    del a_pre, a_post, b_pre, b_post
    gc.collect()
    y = np.concatenate([a_y, b_y])
    ev = np.concatenate([a_ev, b_ev])
    is_test = np.concatenate([np.zeros(len(a_y), bool), np.ones(len(b_y), bool)])
    print(f"pooled {len(y)} crops | events: {dict(zip(*np.unique(ev, return_counts=True)))}", flush=True)

    results, sec = {}, None
    for variant in args.variants:
        for held in args.held:
            for seed in args.seeds:
                nm = f"{held}_{variant}_s{seed}"
                path = f"{args.out}/runs/{nm}.json"
                if os.path.exists(path):
                    results[(variant, held, seed)] = json.load(open(path))
                    continue
                if sec is not None and time.time() + sec * 1.1 > deadline:
                    print(f"  time budget: skip {nm}", flush=True)
                    continue
                tr = (ev != held) if variant == "all" else (np.isin(ev, HURR) & (ev != held))
                te = (ev == held) & is_test
                print(f"\n=== {nm} | train {tr.sum()} crops {np.bincount(y[tr], minlength=4).tolist()} | "
                      f"test {te.sum()} crops {np.bincount(y[te], minlength=4).tolist()} "
                      f"| [{(time.time() - t_start) / 3600:.2f}h]", flush=True)
                t0 = time.time()
                a = copy.copy(args)
                a.seed = seed
                rows_tr, rows_te = np.flatnonzero(tr), np.flatnonzero(te)
                model, mean, std, tsec = fit(cfg, P, Q, rows_tr, y[rows_tr], args.steps, args.alpha, a, dev)
                Pt = predict_rows(model, P, Q, rows_te, cfg["size"], mean, std, dev, args.bs * 2, args.tta)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                sec = time.time() - t0
                yt, pred = y[rows_te], Pt.argmax(1)
                rec = {"name": nm, "held": held, "variant": variant, "seed": seed, "steps": args.steps,
                       "alpha": args.alpha, "id": args.id, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                       "macro_f1": float(macro(yt, pred)),
                       "per_class_f1": f1_score(yt, pred, average=None, labels=range(4)).round(4).tolist(),
                       "majority_macro_f1": float(majority_macro_f1(yt)),
                       "confusion": confusion_matrix(yt, pred, labels=range(4)).tolist(),
                       "test_class_counts": np.bincount(yt, minlength=4).tolist(), "sec_total": sec}
                np.savez_compressed(f"{args.out}/probs/{nm}.npz", rows=rows_te, proba=Pt, y=yt)
                json.dump(rec, open(path, "w"), indent=1)
                results[(variant, held, seed)] = rec
                print(f"  macro-F1 {rec['macro_f1']:.4f} (majority-class reference {rec['majority_macro_f1']:.3f}) "
                      f"| per-class {rec['per_class_f1']} | {sec / 60:.0f} min", flush=True)
                print(np.array(rec["confusion"]), flush=True)
                sync(args)

    print("\n=== PROTOCOL B, fine-tuned model: macro-F1 on the unseen hurricane ===")
    summary = {}
    short = {"hurricane-matthew": "Matthew", "hurricane-michael": "Michael", "hurricane-harvey": "Harvey"}
    for variant in args.variants:
        row, ref = [], REF_FROZEN[variant]
        for held in args.held:
            f1s = [results[(variant, held, s)]["macro_f1"] for s in args.seeds if (variant, held, s) in results]
            row.append(float(np.mean(f1s)) if f1s else float("nan"))
        summary[variant] = {"per_event": dict(zip(args.held, row)), "mean": float(np.nanmean(row))}
        cells = " | ".join(f"{short.get(h, h)} {v:.3f}" for h, v in zip(args.held, row))
        print(f"  train on {variant:10s}: {cells} | mean {np.nanmean(row):.3f}   "
              f"(frozen LR DINOv2: {' / '.join(f'{r:.3f}' for r in ref)}, mean {np.mean(ref):.3f})")
    print(f"  in-event oracle, frozen LR DINOv2 (reference ceiling): "
          f"{' / '.join(f'{r:.3f}' for r in REF_ORACLE)}")
    json.dump(summary, open(f"{args.out}/protocol_b_ft.json", "w"), indent=2)
    sync(args, f"{args.tag}: results")
    print(f"\ndone in {(time.time() - t_start) / 3600:.2f}h")


if __name__ == "__main__":
    main()
