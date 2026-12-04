#!/usr/bin/env python
"""
protocol_b_prior_em.py - label-free per-event prior adaptation of the saved protocol B probabilities (CPU only).

Input: the files written by protocol_b_ft.py, results/protocol_b_ft/probs/<held>_<variant>_s<seed>.npz
       (keys rows, proba, y). The model was trained with fully class-balanced sampling (alpha = 1), so its
       effective training prior is uniform; pass --train-prior if you used another alpha.

For every run: estimate the class prior of the held-out hurricane from the predictions alone (EM, no labels),
reweight the posteriors with it, and compare the macro-F1 with the raw argmax. The true prior (from y) is only
used to report how good the estimate is, never to adapt.

The setting is fixed in advance (damp = 1, standard EM). damp = 0.5 is printed as a sensitivity check only:
do not pick the setting from the held-out scores.

Usage (repo root):
  python scripts/protocol_b_prior_em.py --probs results/protocol_b_ft/probs --out results/protocol_b_prior_em
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapt_utils import K, adjust, class_share, em_prior, metrics  # noqa: E402

NAME = re.compile(r"^(?P<held>hurricane-[a-z]+)_(?P<variant>hurricanes|all)_s(?P<seed>\d+)\.npz$")
SHORT = {"hurricane-matthew": "Matthew", "hurricane-michael": "Michael", "hurricane-harvey": "Harvey"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="folder with <held>_<variant>_s<seed>.npz")
    ap.add_argument("--out", default="results/protocol_b_prior_em")
    ap.add_argument("--train-prior", type=float, nargs=K, default=[0.25] * K)
    ap.add_argument("--damp", type=float, nargs="+", default=[1.0, 0.5], help="first value = the main setting")
    ap.add_argument("--floor", type=float, default=1e-3, help="minimum estimated class prior")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tp = np.array(a.train_prior, float)
    tp /= tp.sum()

    runs = []
    for f in sorted(glob.glob(os.path.join(a.probs, "*.npz"))):
        m = NAME.match(os.path.basename(f))
        if not m:
            continue
        z = np.load(f)
        y, P = z["y"].astype(int), z["proba"].astype(np.float64)
        est = em_prior(P, tp, floor=a.floor)
        true = class_share(y)
        rec = {"held": m["held"], "variant": m["variant"], "seed": int(m["seed"]), "n_test": int(len(y)),
               "true_prior": true.round(4).tolist(), "est_prior": est.round(4).tolist(),
               "prior_l1_error": float(np.abs(est - true).sum()),
               "raw": metrics(y, P), "em": {}}
        for d in a.damp:
            rec["em"][f"damp{d:g}"] = metrics(y, adjust(P, tp, est, d))
        runs.append(rec)

    if not runs:
        sys.exit(f"no <held>_<variant>_s<seed>.npz files found in {a.probs}")

    main_key = f"damp{a.damp[0]:g}"
    print(f"train prior {tp.round(3).tolist()} | main setting {main_key} | prior floor {a.floor}\n")
    print(f"{'run':34s} {'raw':>6s} " + " ".join(f"{'EM ' + k:>10s}" for k in runs[0]["em"]) + "   prior L1 err")
    for r in runs:
        nm = f"{SHORT.get(r['held'], r['held'])} / {r['variant']} / s{r['seed']}"
        print(f"{nm:34s} {r['raw']['macro_f1']:6.3f} "
              + " ".join(f"{r['em'][k]['macro_f1']:10.3f}" for k in r["em"]) + f"   {r['prior_l1_error']:.3f}")
        print(f"{'':34s} true prior {r['true_prior']} | estimated {r['est_prior']}")

    summary = {}
    print("\nmean over held-out hurricanes and seeds")
    for variant in ("hurricanes", "all"):
        rs = [r for r in runs if r["variant"] == variant]
        if not rs:
            continue
        s = {"n_runs": len(rs), "raw": float(np.mean([r["raw"]["macro_f1"] for r in rs]))}
        for k in rs[0]["em"]:
            s[f"em_{k}"] = float(np.mean([r["em"][k]["macro_f1"] for r in rs]))
        s["prior_l1_error"] = float(np.mean([r["prior_l1_error"] for r in rs]))
        summary[variant] = s
        print(f"  train on {variant:10s}: raw {s['raw']:.3f} | " +
              " | ".join(f"EM {k} {s['em_' + k]:.3f}" for k in rs[0]["em"]) + f" | prior L1 error {s['prior_l1_error']:.3f}")

    json.dump({"train_prior": tp.tolist(), "main": main_key, "floor": a.floor, "runs": runs, "summary": summary},
              open(os.path.join(a.out, "prior_em.json"), "w"), indent=1)
    print(f"\nsaved {a.out}/prior_em.json")


if __name__ == "__main__":
    main()
