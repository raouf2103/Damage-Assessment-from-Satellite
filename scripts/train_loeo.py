#!/usr/bin/env python
"""
train_loeo.py - protocol B (leave-one-event-out) for the FINE-TUNED siamese finalists.

Question: the end-to-end fine-tuned models of train_full*.py reach ~0.81 macro-F1 under the official split
(protocol A). Does that survive on a hurricane they never saw, or is it event-specific like the frozen
embeddings of the README (about 0.25-0.27 macro-F1 in protocol B)?

Design (no test label is used for any choice)
  * training pool = the FULL official train split (crops cut from the raw images with the same builder as
    train_full_v3.py) minus EVERY building of the held-out event.
      --train-on all         (default) all the other events
      --train-on hurricanes  only the two other hurricanes
  * same finalist configs (--ids), same number of optimiser steps, same class-weighted sampling (--alpha) as
    train_full_v3.py; one model per (held-out event, config); the last step is used.
  * evaluation = the held-out event's rows of the cached test split (same rows as autosearch / train_full).
  * reported per held-out event: raw and prior-corrected macro-F1 (prior = official HOLD class mix),
    per-class F1, confusion matrix, 95% image-level bootstrap CI, the majority-class baseline of that event,
    and, for contrast, the macro-F1 of the same model on test rows of events that WERE in its training pool.
  * fold-major order, resumable (finished runs found in --out are skipped), time-budgeted.

Needs, in the same folder: train_full_v3.py, autosearch.py, finetune_siamese.py, crop_modes.py (and src/).

FIRST run the smoke test (a few minutes, tiny subset, meaningless scores, written to <out>_smoke):
  python scripts/train_loeo.py --index data/index.csv --cache $CACHE --search results/search \
      --ids c6dfc61b c5e44bee --out /kaggle/working/loeo --smoke

Then the real run (3 held-out hurricanes x 2 configs):
  python scripts/train_loeo.py --index data/index.csv --cache $CACHE --search results/search \
      --ids c6dfc61b c5e44bee --out /kaggle/working/loeo --hours 7

--index must be an index.csv whose raw image paths exist in THIS session (rebuild it with src.build_index).
--cache is the crop cache that holds test/ (meta.csv + shards), e.g. the shared xbd_cache.
"""
import argparse
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import train_full_v3 as tf  # noqa: E402  (crop builder, fit, predict, rebuild_test_crops)
from finetune_siamese import HOLD, load_split  # noqa: E402

HURR = ["hurricane-matthew", "hurricane-michael", "hurricane-harvey"]
CLASS_NAMES = ["no-damage", "minor", "major", "destroyed"]
# README, protocol B, frozen DINOv2 + logistic regression (different training pool: not strictly comparable)
README_REF = {"all": {"hurricane-matthew": 0.264, "hurricane-michael": 0.284, "hurricane-harvey": 0.259},
              "hurricanes": {"hurricane-matthew": 0.288, "hurricane-michael": 0.264, "hurricane-harvey": 0.191}}


# ----------------------------------------------------------------------------- pure evaluation helpers
def f1m(y, p):
    """Macro-F1 over the four classes (a class absent from y and p counts as 0, like embedding_experiments.py)."""
    return float(f1_score(y, p, average="macro", labels=range(4), zero_division=0))


def prior_logit(train_counts, alpha):
    """log(target prior / class mix the model was trained on). Target = official HOLD split (no test labels)."""
    c = np.maximum(np.asarray(train_counts, float), 1.0)
    p_eff = c ** (1.0 - alpha)  # sampling weight ~ count^-alpha  ->  class mass ~ count^(1-alpha)
    p_eff /= p_eff.sum()
    return np.log((HOLD / HOLD.sum()) / p_eff)


def boot_ci(y, pred, groups, n=1000, seed=0):
    """95% CI of the macro-F1, resampling whole images (crops of one image are not independent)."""
    u, inv = np.unique(groups, return_inverse=True)
    by = [np.flatnonzero(inv == i) for i in range(len(u))]
    rng = np.random.default_rng(seed)
    s = []
    for _ in range(n):
        idx = np.concatenate([by[i] for i in rng.integers(0, len(u), len(u))])
        s.append(f1m(y[idx], pred[idx]))
    return np.percentile(s, [2.5, 97.5]).round(4).tolist()


def evaluate_holdout(probs, y, ev, grp, held, lpc, seen_events, n_boot=1000):
    """probs: list of (n_test, 4) probability arrays, one per model (averaged). Returns a JSON-able dict."""
    L = np.log(np.mean(probs, 0) + 1e-9)
    te = ev == held
    seen = np.isin(ev, list(seen_events)) & ~te
    cnt = np.bincount(y[te], minlength=4)
    out = {"n_models": len(probs), "heldout_rows": int(te.sum()), "heldout_class_counts": cnt.tolist(),
           "seen_events": sorted(seen_events), "seen_rows": int(seen.sum()),
           "majority_macro_f1": f1m(y[te], np.full(int(te.sum()), cnt.argmax()))}
    for tag, add in (("raw", 0.0), ("prior_corrected", lpc)):
        pred = (L + add).argmax(1)
        out[tag] = {"heldout_macro_f1": f1m(y[te], pred[te]),
                    "ci95": boot_ci(y[te], pred[te], grp[te], n_boot),
                    "per_class_f1": f1_score(y[te], pred[te], average=None, labels=range(4),
                                             zero_division=0).round(4).tolist(),
                    "confusion": confusion_matrix(y[te], pred[te], labels=range(4)).tolist(),
                    "seen_events_macro_f1": f1m(y[seen], pred[seen]) if seen.any() else None}
    return out


def print_summary(results, train_on):
    ref = README_REF[train_on]
    print("\n" + "=" * 96)
    print(f"PROTOCOL B, fine-tuned models, train on: {train_on}   (macro-F1 on the held-out event's test rows)")
    print(f"{'held-out event':20s} {'raw':>7s} {'prior-corr.':>11s} {'95% CI (prior)':>18s} {'majority':>9s} "
          f"{'seen-events':>11s} {'README LR':>9s}")
    rows = []
    for held, r in results.items():
        p = r["prior_corrected"]
        ci = f"[{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}]"
        seen = p["seen_events_macro_f1"]
        print(f"{held:20s} {r['raw']['heldout_macro_f1']:7.3f} {p['heldout_macro_f1']:11.3f} {ci:>18s} "
              f"{r['majority_macro_f1']:9.3f} {'-' if seen is None else format(seen, '.3f'):>11s} "
              f"{ref.get(held, float('nan')):9.3f}")
        rows.append((r["raw"]["heldout_macro_f1"], p["heldout_macro_f1"]))
    if rows:
        m = np.mean(rows, 0)
        print(f"{'mean':20s} {m[0]:7.3f} {m[1]:11.3f}")
    print("'seen-events' = same model on test rows of events that were in its training pool (protocol-A-like).")
    print("'README LR' = frozen DINOv2 + logistic regression of the README (different training pool).")
    print("=" * 96)


# ----------------------------------------------------------------------------- misc
def make_smoke_index(index_csv, out_dir, per_event=40):
    """Tiny index: `per_event` train images per event (all other splits untouched) -> crops in about a minute."""
    d = pd.read_csv(index_csv)
    tr = d[d.split == "train"]
    imgs = set(tr.drop_duplicates("image").groupby("event").head(per_event).image)
    keep = pd.concat([tr[tr.image.isin(imgs)], d[d.split != "train"]])
    path = os.path.join(out_dir, "smoke_index.csv")
    keep.to_csv(path, index=False)
    return path


def find_ref(search_dir, cid):
    """Search-run json of a finalist (stage 2/3, full data): gives its config and its training time."""
    hits = sorted(glob.glob(f"{search_dir}/runs/{cid}_e*_f0_fr100.json"))
    if not hits:
        raise FileNotFoundError(f"no {search_dir}/runs/{cid}_e*_f0_fr100.json - check --search and --ids")
    return json.load(open(hits[-1]))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="index.csv with raw image paths valid in this session")
    ap.add_argument("--cache", required=True, help="crop cache holding the test split")
    ap.add_argument("--search", required=True, help="autosearch output dir (contains runs/*.json)")
    ap.add_argument("--ids", nargs="+", required=True, help="config ids of the finalists")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdouts", nargs="+", default=HURR, help="events to hold out, one at a time")
    ap.add_argument("--train-on", default="all", choices=["all", "hurricanes"])
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--alpha", type=float, default=0.5, help="class weight ~ count^-alpha (as train_full_v3)")
    ap.add_argument("--steps", type=int, default=None, help="default: same as the search (epochs * 40808 / bs)")
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--nd-frac", type=float, default=1.0, help="share of no-damage buildings to keep (RAM)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", default="clamp", choices=["clamp", "centre"])
    ap.add_argument("--mark", default="none", choices=["none", "box"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check (own output folder, meaningless scores)")
    args = ap.parse_args()

    if args.smoke:
        args.out = args.out.rstrip("/") + "_smoke"  # never mix smoke files with real runs (resume logic!)
        args.steps, args.tta, args.n_boot = args.steps or 30, 1, 50
        args.holdouts, args.ids = args.holdouts[:1], args.ids[:1]
    t_start = time.time()
    deadline = t_start + args.hours * 3600 - 10 * 60
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.out}/runs", exist_ok=True)
    os.makedirs(f"{args.out}/probs", exist_ok=True)
    if args.smoke:
        args.index = make_smoke_index(args.index, args.out)
        print("SMOKE RUN: tiny subset, few steps, scores are meaningless; output in", args.out, flush=True)

    cfgs, ref = {}, {}
    for cid in args.ids:
        ref[cid] = find_ref(args.search, cid)
        cfgs[cid] = ref[cid]["cfg"]
    print("models:", {c: f"{v['fam']} s{v['size']}" for c, v in cfgs.items()}, flush=True)

    # test split first (before the big allocation); same rows/order as autosearch and train_full
    te_pre, te_post, yte, gte, evte = load_split(args.cache, "test")
    for h in args.holdouts:
        n_h = int((evte == h).sum())
        print(f"test rows of {h}: {n_h}", flush=True)
        assert n_h > 0, f"no test rows for event '{h}' (events in test: {sorted(set(map(str, evte)))})"
    tf.CROP_CFG.update(crop=args.crop, mark=args.mark)  # before the worker pool forks
    if (args.crop, args.mark) != ("clamp", "none"):
        te_pre, te_post = tf.rebuild_test_crops(args.index, args.cache, args.workers, yte)

    P, Q, rows, y, meta = tf.build_full_train(args.index, args.nd_frac, args.workers, args.seed)
    ev_tr = meta.event.astype(str).values  # aligned with rows / y
    steps = args.steps or ref[args.ids[0]]["epochs"] * 40808 // args.bs
    print(f"steps per model {steps} | train-on {args.train_on} | holdouts {args.holdouts} | "
          f"setup {(time.time() - t_start) / 60:.1f} min", flush=True)

    sec, results = {}, {}
    for held in args.holdouts:  # fold-major: every config on one held-out event before the next event
        if args.train_on == "hurricanes":
            mask = np.isin(ev_tr, HURR) & (ev_tr != held)
        else:
            mask = ev_tr != held
        sel = np.flatnonzero(mask)
        assert len(sel) > 0, f"empty training pool for held-out {held}"
        counts = np.bincount(y[sel], minlength=4)
        train_events = sorted(set(ev_tr[sel]))
        assert held not in train_events
        done = {}
        for cid in args.ids:
            nm = f"{cid}_loeo_{args.train_on}_{held}_a{int(args.alpha * 100)}"
            path, pp = f"{args.out}/runs/{nm}.json", f"{args.out}/probs/{nm}.npz"
            if os.path.exists(path) and os.path.exists(pp):
                done[cid] = pp
                continue
            est = sec.get(cid, ref[cid]["sec_total"] * 1.15)
            if time.time() + est > deadline:
                print(f"  time budget: skip {nm} (needs ~{est / 60:.0f} min)", flush=True)
                continue
            cfg = cfgs[cid]
            print(f"\n=== {nm} | {cfg['fam']} s{cfg['size']} | train {len(sel)} crops from {len(train_events)} "
                  f"events, class counts {counts.tolist()} | [{(time.time() - t_start) / 3600:.2f}h]", flush=True)
            t0 = time.time()
            model, mean, std, tsec = tf.fit(cfg, P, Q, rows[sel], y[sel], steps, args.alpha, args, dev)
            Pt = tf.predict(model, te_pre, te_post, cfg["size"], mean, std, dev, args.bs * 2, args.tta)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            sec[cid] = time.time() - t0
            np.savez_compressed(pp, test_proba=Pt)
            te = evte == held
            rec = {"id": cid, "cfg": cfg, "heldout": held, "train_on": args.train_on, "alpha": args.alpha,
                   "steps": steps, "tta": args.tta, "crop": args.crop, "mark": args.mark,
                   "n_train": int(len(sel)), "train_class_counts": counts.tolist(), "train_events": train_events,
                   "heldout_f1_raw_monitor": f1m(yte[te], Pt[te].argmax(1)),
                   "sec_train": tsec, "sec_total": sec[cid], "probs": pp}
            json.dump(rec, open(path, "w"), indent=1)
            done[cid] = pp
            print(f"  {held}: raw macro-F1 {rec['heldout_f1_raw_monitor']:.4f} | {sec[cid] / 60:.0f} min", flush=True)

        if len(done) == len(args.ids):
            r0 = json.load(open(f"{args.out}/runs/{args.ids[0]}_loeo_{args.train_on}_{held}_a{int(args.alpha * 100)}.json"))
            lpc = prior_logit(r0["train_class_counts"], args.alpha)
            probs = [np.load(done[cid])["test_proba"] for cid in args.ids]
            results[held] = evaluate_holdout(probs, yte, evte, gte, held, lpc, r0["train_events"], args.n_boot)
            results[held]["models"] = args.ids
            r = results[held]
            print(f"\n[{held}] raw {r['raw']['heldout_macro_f1']:.4f} | prior-corrected "
                  f"{r['prior_corrected']['heldout_macro_f1']:.4f} {r['prior_corrected']['ci95']} | "
                  f"majority {r['majority_macro_f1']:.3f} | per-class {r['prior_corrected']['per_class_f1']}", flush=True)
            json.dump({"train_on": args.train_on, "alpha": args.alpha, "crop": args.crop, "mark": args.mark,
                       "steps": steps, "smoke": args.smoke, "results": results},
                      open(f"{args.out}/loeo_results.json", "w"), indent=2)

    if results:
        print_summary(results, args.train_on)
    else:
        print("no held-out event finished for all models - nothing to evaluate")
    print(f"\ndone in {(time.time() - t_start) / 3600:.2f}h")


if __name__ == "__main__":
    main()
