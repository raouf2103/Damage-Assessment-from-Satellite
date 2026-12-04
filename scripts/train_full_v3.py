#!/usr/bin/env python
"""
train_full_v3.py - retrain the autosearch finalists on the FULL official train split (not train_bal).
v3 adds --crop centre|clamp (window always centred on the building, edge-replicated, instead of clamped) and
--mark box|none (1 px outline of the target building drawn on both crops); see crop_modes.py. The test crops are
rebuilt from the raw images with the same options (same buildings, same order as the cached test split).

Why: train_bal keeps ~31% of the train buildings (all classes capped at the smallest one), so ~100k
no-damage crops are never seen, and validation happens on an artificial 25/25/25/25 mix.
Here:
  * crops of all usable train buildings are cut from the raw xBD images straight into RAM
    (same 128 px window + same black-crop filter as cache_crops.py / load_split)
  * GroupKFold(5) by image on the full set -> validation folds have the NATURAL class mix
  * same configs and the same number of optimisation steps as the search (equal GPU cost), but each
    batch is drawn from the whole fold-train pool with class weights ~ count^-alpha
    (alpha=0 natural, 1 fully balanced, default 0.5 = sqrt balancing)
  * fold-major order (all models on fold 0, then fold 1, ...), resumable, time-budgeted:
    at any stop, every model covers the same folds
  * final: mean of the models, prior correction + per-class offsets tuned on the OOF rows only
    (reweighted to the HOLD class mix like autosearch.stack), applied ONCE to test;
    paired image-level bootstrap against the old train_bal result (--old-pred)

Test rows/labels are the cached test split (same rows as autosearch), never used for selection.

Example (Kaggle)
  python scripts/train_full.py --index $CACHE/index.csv --cache $CACHE --search results/search \
      --ids c6dfc61b c5e44bee --out /kaggle/working/full --hours 7 --repo /kaggle/working/repo
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from autosearch import build_model, norm_of, tune_offsets  # noqa: E402
from finetune_siamese import HOLD, label_of, load_split, loss_fn, predict, prep  # noqa: E402
from src.crops import black_fraction, window_box  # noqa: E402
from crop_modes import make_crops  # noqa: E402

CROP = 128
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


# ----------------------------------------------------------------------------- full-train crops
CROP_CFG = {"crop": "clamp", "mark": "none"}  # set in main() before the worker pool is forked


def _crop_group(job):
    pre_path, post_path, pos, boxes = job
    pre, post = Image.open(pre_path).convert("RGB"), Image.open(post_path).convert("RGB")
    A, B, bp, bq = make_crops(pre, post, boxes, size=CROP, **CROP_CFG)
    return pos, A, B, bp, bq


def mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def build_full_train(index_csv, nd_frac, workers, seed, black_thr=0.05, mem_share=0.6):
    df = pd.read_csv(index_csv)
    tr = df[(df.split == "train") & df.subtype.isin(CLASSES) & ~df.border.astype(bool)]
    tr = tr.drop_duplicates("uid").sort_values(["pre_path", "post_path", "uid"], kind="stable").reset_index(drop=True)
    assert os.path.exists(tr.pre_path.iloc[0]), (
        f"raw image not found: {tr.pre_path.iloc[0]} - attach the raw xBD dataset used to build index.csv")

    need = len(tr) * CROP * CROP * 3 * 2
    avail = mem_available()
    if avail and need > mem_share * avail:  # keep every damaged building, thin out no-damage to fit in RAM
        nd = (tr.subtype == "no-damage").sum()
        room = int(mem_share * avail / (CROP * CROP * 3 * 2)) - (len(tr) - nd)
        nd_frac = min(nd_frac, max(0.1, room / nd))
        print(f"RAM: need {need / 1e9:.1f} GB of {avail / 1e9:.1f} GB available -> keeping {nd_frac:.0%} of no-damage",
              flush=True)
    if nd_frac < 1.0:
        rng = np.random.default_rng(seed)
        drop = (tr.subtype == "no-damage").values & (rng.random(len(tr)) > nd_frac)
        tr = tr[~drop].reset_index(drop=True)

    n = len(tr)
    print(f"full train: {n} buildings, {tr.image.nunique()} images, "
          f"{n * CROP * CROP * 3 * 2 / 1e9:.1f} GB of crops", flush=True)
    pre = np.empty((n, CROP, CROP, 3), np.uint8)
    post = np.empty_like(pre)
    bp, bq = np.zeros(n, np.float32), np.zeros(n, np.float32)
    jobs = [(pp, qp, g.index.values, g[["x0", "y0", "x1", "y1"]].values)
            for (pp, qp), g in tr.groupby(["pre_path", "post_path"], sort=False)]
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for k, (pos, A, B, a, b) in enumerate(pool.imap_unordered(_crop_group, jobs, chunksize=4)):
            pre[pos], post[pos], bp[pos], bq[pos] = A, B, a, b
            if (k + 1) % 500 == 0:
                print(f"  cropped {k + 1}/{len(jobs)} image pairs ({time.time() - t0:.0f}s)", flush=True)
    keep = (bp <= black_thr) & (bq <= black_thr)
    rows = np.flatnonzero(keep)  # index into pre/post; no 15 GB compaction copy
    y = np.array([label_of(s) for s in tr.subtype.values])[rows].astype(np.int64)
    meta = tr.iloc[rows].reset_index(drop=True)
    print(f"  done in {time.time() - t0:.0f}s | kept {len(rows)} after black filter | class counts "
          f"{np.bincount(y, minlength=4).tolist()}", flush=True)
    return torch.from_numpy(pre), torch.from_numpy(post), rows, y, meta


# ----------------------------------------------------------------------------- train / predict
def predict_rows(model, P, Q, rows, size, mean, std, dev, bs, tta, chunk=4096):
    out = []
    for i in range(0, len(rows), chunk):
        r = torch.from_numpy(rows[i:i + chunk])
        out.append(predict(model, P[r], Q[r], size, mean, std, dev, bs, tta))
    return np.concatenate(out)


def fit(cfg, P, Q, rows, y, steps, alpha, args, dev):
    torch.manual_seed(args.seed)
    model = build_model(cfg, dev)
    mean, std = norm_of(model, dev)
    bb = list(model.bb.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr_bb"]}, {"params": other, "lr": cfg["lr_head"]}],
                            weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    warm = max(50, int(0.08 * steps))  # same schedule as autosearch.fit_predict
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    cnt = np.bincount(y, minlength=4).astype(float)
    w = cnt[y] ** -alpha
    w /= w.sum()
    rng = np.random.default_rng(args.seed)
    t0, run = time.time(), 0.0
    model.train()
    for step in range(steps):
        pick = rng.choice(len(y), args.bs, p=w)
        mult = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, steps - warm)))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * mult
        idx = torch.from_numpy(rows[pick])
        a, b = prep(P[idx], Q[idx], cfg["size"], mean, std, dev, train=True)
        yy = torch.from_numpy(y[pick]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            c, o = model(a, b)
        loss = loss_fn(c, o, yy, cfg["smoothing"], cfg["lam"], None)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        run += loss.item()
        if (step + 1) % 500 == 0:
            print(f"    step {step + 1}/{steps} loss {run / 500:.4f} ({time.time() - t0:.0f}s)", flush=True)
            run = 0.0
    return model, mean, std, time.time() - t0


# ----------------------------------------------------------------------------- evaluation
def macro(y, p, w=None):
    return f1_score(y, p, average="macro", sample_weight=w)


def evaluate(args, y, groups_te, yte, evte, done):
    """done: {fold: {cid: npz path}} for folds that every model finished."""
    folds = sorted(done)
    ids = sorted(done[folds[0]])
    va = np.concatenate([np.load(done[f][ids[0]])["val_idx"] for f in folds])
    oof = np.zeros((len(ids), len(y), 4), np.float32)
    tst = np.zeros((len(ids), len(yte), 4), np.float32)
    for m, cid in enumerate(ids):
        for f in folds:
            z = np.load(done[f][cid])
            oof[m, z["val_idx"]] = z["val_proba"]
            tst[m] += z["test_proba"] / len(folds)
    yv = y[va]
    hold = HOLD / HOLD.sum()
    w = (hold / (np.bincount(yv, minlength=4) / len(yv)))[yv]  # OOF rows -> HOLD class mix
    cnt = np.bincount(y, minlength=4).astype(float)
    p_eff = cnt ** (1 - args.alpha)
    p_eff /= p_eff.sum()  # class mix the models were trained on
    lpc = np.log(hold / p_eff)

    print(f"\n=== EVALUATION: {len(ids)} models x folds {folds} | OOF rows {len(va)} (natural mix) ===")
    out = {"folds": folds, "models": ids, "alpha": args.alpha, "n_oof": int(len(va)), "candidates": {}}
    for m, cid in enumerate(ids):
        Lo, Lt = np.log(oof[m, va] + 1e-9), np.log(tst[m] + 1e-9)
        print(f"  {cid}: OOF+prior {macro(yv, (Lo + lpc).argmax(1), w):.4f} | test+prior {macro(yte, (Lt + lpc).argmax(1)):.4f}")
    Lo, Lt = np.log(oof[:, va].mean(0) + 1e-9), np.log(tst.mean(0) + 1e-9)
    cands = {"mean+raw": (macro(yv, Lo.argmax(1), w), Lt.argmax(1), None),
             "mean+prior": (macro(yv, (Lo + lpc).argmax(1), w), (Lt + lpc).argmax(1), None)}
    b, sc = tune_offsets(Lo, yv, w, lpc)
    cands["mean+tuned"] = (sc, (Lt + b).argmax(1), (b - lpc).round(3).tolist())
    best = max(cands, key=lambda k: cands[k][0])  # chosen on OOF only
    print("\ncandidate     | OOF (hold-reweighted) | test (monitoring)")
    for k, (s, pred, off) in cands.items():
        tf = macro(yte, pred)
        print(f"  {k:12s} {s:.4f} | {tf:.4f}{'   <-- chosen' if k == best else ''}")
        out["candidates"][k] = {"oof_f1": float(s), "test_f1": float(tf), "offsets": off}
    pred = cands[best][1]
    out["chosen_on_oof"] = best
    out["final"] = {"test_macro_f1": float(macro(yte, pred)),
                    "per_class_f1": f1_score(yte, pred, average=None).round(4).tolist(),
                    "confusion": confusion_matrix(yte, pred).tolist(),
                    "per_event_macro_f1": {e: float(macro(yte[evte == e], pred[evte == e]))
                                           for e in np.unique(evte) if (evte == e).sum() > 50}}
    print(f"\nFINAL (full train) test macro-F1 {out['final']['test_macro_f1']:.4f} | per-class {out['final']['per_class_f1']}")
    print(np.array(out["final"]["confusion"]))

    if args.old_pred and os.path.exists(args.old_pred):
        old = np.load(args.old_pred)
        u, inv = np.unique(groups_te, return_inverse=True)
        by = [np.flatnonzero(inv == i) for i in range(len(u))]
        rng = np.random.default_rng(0)
        d = []
        for _ in range(1000):
            s = np.concatenate([by[i] for i in rng.integers(0, len(u), len(u))])
            d.append(macro(yte[s], pred[s]) - macro(yte[s], old[s]))
        d = np.array(d)
        out["vs_train_bal"] = {"old_test_f1": float(macro(yte, old)), "diff_mean": float(d.mean()),
                               "ci95": np.percentile(d, [2.5, 97.5]).tolist(), "p_better": float((d > 0).mean())}
        v = out["vs_train_bal"]
        print(f"\nvs train_bal result ({v['old_test_f1']:.4f}): diff {v['diff_mean']:+.4f} | "
              f"95% CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | P(better) {v['p_better']:.2f}")
    json.dump(out, open(f"{args.out}/full_results.json", "w"), indent=2)
    np.save(f"{args.out}/full_test_pred.npy", pred)
    np.save(f"{args.out}/full_test_proba_mean.npy", tst.mean(0))
    return out


# ----------------------------------------------------------------------------- misc
def sync(args, msg=None):
    msg = msg or f"{args.tag}: progress"
    if not args.repo:
        return
    try:
        dst = f"{args.repo}/results/{args.tag}"
        shutil.copytree(args.out, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pt"))
        url = f"https://{os.environ.get('GH_TOKEN', '')}@{args.remote}"
        for cmd in (["git", "add", "-f", f"results/{args.tag}"], ["git", "commit", "-m", msg],
                    ["git", "pull", "--rebase", url, "main"], ["git", "push", url, "main"]):
            subprocess.run(cmd, cwd=args.repo, capture_output=True, timeout=300)
        print(f"  (synced results/{args.tag} to GitHub)", flush=True)
    except Exception as e:
        print(f"  (sync skipped: {type(e).__name__})", flush=True)


def rebuild_test_crops(index_csv, cache, workers, yte):
    """Test crops from the raw images with the current CROP_CFG: same buildings, same order as the cached split."""
    m = pd.read_csv(f"{cache}/test/meta.csv")
    keep = ~((m.black_pre > 0.05) | (m.black_post > 0.05)).values
    keep &= np.array([label_of(x) for x in m.subtype]) >= 0
    uids = m.uid.values[keep]
    d = pd.read_csv(index_csv).drop_duplicates("uid").set_index("uid").loc[uids].reset_index()
    assert len(d) == len(yte) and np.array_equal(np.array([label_of(x) for x in d.subtype]), yte), \
        "rebuilt test rows differ from the cached test split"
    n = len(d)
    pre = np.empty((n, CROP, CROP, 3), np.uint8)
    post = np.empty_like(pre)
    jobs = [(pp, qp, g.index.values, g[["x0", "y0", "x1", "y1"]].values)
            for (pp, qp), g in d.groupby(["pre_path", "post_path"], sort=False)]
    with mp.get_context("fork").Pool(workers) as pool:
        for pos, A, B, _, _ in pool.imap_unordered(_crop_group, jobs, chunksize=4):
            pre[pos], post[pos] = A, B
    return torch.from_numpy(pre), torch.from_numpy(post)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="index.csv with raw image paths and boxes")
    ap.add_argument("--cache", required=True, help="crop cache holding the test split (same rows as autosearch)")
    ap.add_argument("--search", required=True, help="autosearch output (runs/*.json) to read the configs from")
    ap.add_argument("--ids", nargs="+", required=True, help="config ids of the finalists")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--alpha", type=float, default=0.5, help="class weight ~ count^-alpha (0 natural, 1 balanced)")
    ap.add_argument("--steps", type=int, default=None, help="default: same as the search run (epochs * 40808 / bs)")
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--nd-frac", type=float, default=1.0, help="share of no-damage buildings to keep (RAM)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--old-pred", default=None, help="final_test_pred.npy of the train_bal search, for the bootstrap")
    ap.add_argument("--crop", default="clamp", choices=["clamp", "centre"], help="window placement near the image edge")
    ap.add_argument("--mark", default="none", choices=["none", "box"], help="draw the target building's outline on the crops")
    ap.add_argument("--tag", default="full", help="experiment label: used in run-file names and as results/<tag> in --repo")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--remote", default="github.com/D3EX/xbd-damage-assessment.git")
    args = ap.parse_args()
    CROP_CFG.update(crop=args.crop, mark=args.mark)

    t_start = time.time()
    deadline = t_start + args.hours * 3600 - 10 * 60  # keep 10 min for evaluation + sync
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.out}/runs", exist_ok=True)
    os.makedirs(f"{args.out}/probs", exist_ok=True)

    cfgs, ref = {}, {}
    for cid in args.ids:  # config + timing of the search's fold-0 run
        r = json.load(open(f"{args.search}/runs/{cid}_e8_f0_fr100.json"))
        cfgs[cid], ref[cid] = r["cfg"], r
    print("models:", {c: f"{v['fam']} s{v['size']}" for c, v in cfgs.items()}, flush=True)

    te_pre, te_post, yte, _, evte = load_split(args.cache, "test")  # before the big allocation
    groups_te = pd.read_csv(f"{args.cache}/test/meta.csv")
    keep_te = ~((groups_te.black_pre > 0.05) | (groups_te.black_post > 0.05)).values
    keep_te &= np.array([label_of(s) for s in groups_te.subtype]) >= 0
    groups_te = groups_te[keep_te].image.astype(str).values
    assert len(groups_te) == len(yte)
    print(f"test {len(yte)}", flush=True)
    if (args.crop, args.mark) != ("clamp", "none"):  # test inputs must be built exactly like the training inputs
        t0 = time.time()
        te_pre, te_post = rebuild_test_crops(args.index, args.cache, args.workers, yte)
        print(f"test crops rebuilt with crop={args.crop} mark={args.mark} ({time.time() - t0:.0f}s)", flush=True)

    P, Q, rows, y, meta = build_full_train(args.index, args.nd_frac, args.workers, args.seed)
    groups = meta.image.astype(str).values
    meta[["uid", "image", "event", "subtype"]].to_csv(f"{args.out}/full_train_meta.csv", index=False)
    splits = list(GroupKFold(5).split(np.zeros(len(y)), y, groups))
    # same optimiser steps as the search: 8 epochs over a 4/5 train_bal fold (40808 crops)
    steps = args.steps or ref[args.ids[0]]["epochs"] * 40808 // args.bs
    cnt = np.bincount(y, minlength=4).astype(float)
    mix = cnt ** (1 - args.alpha)
    print(f"steps per model {steps} | sampled class mix {(mix / mix.sum()).round(3).tolist()} | "
          f"crop {(time.time() - t_start) / 60:.1f} min", flush=True)

    done, sec = {}, {}
    for f in args.folds:  # fold-major
        tr_idx, va_idx = splits[f]
        for cid in args.ids:
            nm = f"{cid}_{args.tag}_a{int(args.alpha * 100)}_f{f}"
            path, pp = f"{args.out}/runs/{nm}.json", f"{args.out}/probs/{nm}.npz"
            if os.path.exists(path) and os.path.exists(pp):
                done.setdefault(f, {})[cid] = pp
                continue
            est = sec.get(cid, ref[cid]["sec_total"] * 1.15)
            if time.time() + est > deadline:
                print(f"  time budget: skip {nm} (needs ~{est / 60:.0f} min)", flush=True)
                continue
            cfg = cfgs[cid]
            print(f"\n=== {nm} | {cfg['fam']} s{cfg['size']} | train {len(tr_idx)} val {len(va_idx)} "
                  f"| [{(time.time() - t_start) / 3600:.2f}h]", flush=True)
            t0 = time.time()
            model, mean, std, tsec = fit(cfg, P, Q, rows[tr_idx], y[tr_idx], steps, args.alpha, args, dev)
            Pv = predict_rows(model, P, Q, rows[va_idx], cfg["size"], mean, std, dev, args.bs * 2, args.tta)
            Pt = predict(model, te_pre, te_post, cfg["size"], mean, std, dev, args.bs * 2, args.tta)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            sec[cid] = time.time() - t0
            np.savez_compressed(pp, val_idx=va_idx, val_proba=Pv, test_proba=Pt)
            rec = {"id": cid, "cfg": cfg, "fold": f, "alpha": args.alpha, "steps": steps, "tta": args.tta,
                   "val_f1_raw": float(macro(y[va_idx], Pv.argmax(1))),
                   "test_f1_raw_monitor": float(macro(yte, Pt.argmax(1))),
                   "sec_train": tsec, "sec_total": sec[cid], "probs": pp, "crop": args.crop, "mark": args.mark}
            json.dump(rec, open(path, "w"), indent=1)
            done.setdefault(f, {})[cid] = pp
            print(f"  val raw macro-F1 {rec['val_f1_raw']:.4f} (natural mix) | test raw {rec['test_f1_raw_monitor']:.4f} "
                  f"| {sec[cid] / 60:.0f} min", flush=True)
            sync(args)

    complete = {f: d for f, d in done.items() if len(d) == len(args.ids)}
    if not complete:
        print("no fold finished for all models - nothing to evaluate")
        return
    evaluate(args, y, groups_te, yte, evte, complete)
    sync(args, f"{args.tag}: results")
    print(f"\ndone in {(time.time() - t_start) / 3600:.2f}h")


if __name__ == "__main__":
    main()
