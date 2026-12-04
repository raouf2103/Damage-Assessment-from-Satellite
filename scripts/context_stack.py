#!/usr/bin/env python
"""
context_stack.py - second-stage stacker that adds spatial context to the OOF probabilities of autosearch.py.

Damage is spatially correlated, so each building gets features from its neighbours' predicted probabilities
(same image only, labels never used at inference) plus an image-level leave-one-out mean.

Inputs
  --search  folder with runs/ and probs/ (the autosearch output)
  --meta    npz with: ytr, gtr (CV groups), img_tr (image id per row), xy_tr (N,2 centroids in pixels),
                      yte, img_te, xy_te, and optionally ev_tr / ev_te (event names)
            rows must be in the same order as the autosearch caches (load_split order)
Outputs  <search>/context_results.json and context_test_pred.npy

The OOF score is hold-reweighted like autosearch.stack(); the test score is monitoring only.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold


def load_oof(search, n, e2):
    by = {}
    for p in glob.glob(f"{search}/runs/*.json"):
        r = json.load(open(p))
        if r.get("status") == "ok" and r["epochs"] == e2 and r["frac"] == 1.0 and r.get("probs"):
            by.setdefault(r["id"], {})[r["fold"]] = os.path.join(search, "probs", os.path.basename(r["probs"]))
    oof, tst, names = [], [], []
    for cid, folds in by.items():
        if len(folds) < 5:
            continue
        P, T = np.zeros((n, 4), np.float32), []
        for f in range(5):
            z = np.load(folds[f])
            P[z["val_idx"]] = z["val_proba"]
            T.append(z["test_proba"])
        oof.append(P)
        tst.append(np.mean(T, 0))
        names.append(cid)
    if not oof:
        sys.exit("no model with all 5 folds found")
    return np.mean(oof, 0), np.mean(tst, 0), names


def neigh_feats(P, xy, img, k, radius):
    n = len(P)
    wmean, wmax, loo = np.zeros((n, 4), np.float32), np.zeros((n, 1), np.float32), np.zeros((n, 4), np.float32)
    order = np.argsort(img, kind="stable")
    bounds = np.flatnonzero(np.r_[True, img[order][1:] != img[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        g = order[a:b]
        pg = P[g]
        if len(g) == 1:
            wmean[g], wmax[g, 0], loo[g] = pg, 1 - pg[:, 0], pg
            continue
        kk = min(k + 1, len(g))
        d, j = cKDTree(xy[g]).query(xy[g], k=kk)
        d, j = d[:, 1:], j[:, 1:]
        w = np.exp(-(d / radius) ** 2) + 1e-4
        wmean[g] = (w[..., None] * pg[j]).sum(1) / w.sum(1, keepdims=True)
        wmax[g, 0] = (1 - pg[j][..., 0]).max(1)
        loo[g] = (pg.sum(0, keepdims=True) - pg) / (len(g) - 1)
    return np.hstack([wmean, wmax, loo])


def build(P, xy, img, ev, pc, args):
    Pc = P * pc
    Pc /= Pc.sum(1, keepdims=True)
    nf = neigh_feats(Pc, xy, img, args.k, args.radius)
    cols = [np.log(np.clip(P, 1e-6, 1)), nf]
    if ev is not None:
        cols.append(ev[:, None].astype(np.float32))
    return np.hstack(cols)


def tune_offsets(L, y, w, b0):
    score = lambda b: f1_score(y, (L + b).argmax(1), average="macro", sample_weight=w)
    b = b0.copy()
    for _ in range(3):
        for c in (1, 2, 3):
            best = max((score(np.where(np.arange(4) == c, b + d, b)), d) for d in np.linspace(-1.5, 1.5, 31))
            b[c] += best[1]
    return b, score(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--e2", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--radius", type=float, default=60.0, help="kernel radius in the same unit as xy")
    ap.add_argument("--hold", type=float, nargs=4, default=None, help="class mix of the hold split")
    ap.add_argument("--use-event", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    m = np.load(args.meta, allow_pickle=True)
    ytr, gtr, yte = m["ytr"], m["gtr"], m["yte"]
    n = len(ytr)
    Po, Pt, names = load_oof(args.search, n, args.e2)
    print(f"{len(names)} complete models averaged | train {n} test {len(yte)}")

    if args.hold is not None:
        hold = np.array(args.hold, float)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from finetune_siamese import HOLD as hold
    hold = hold / hold.sum()
    tp = np.bincount(ytr, minlength=4) / n
    pc = hold / tp
    w = pc[ytr]

    evo = evt = None
    if args.use_event and "ev_tr" in m.files:
        cats = {e: i for i, e in enumerate(np.unique(m["ev_tr"]))}
        evo = np.array([cats[e] for e in m["ev_tr"]], np.float32)
        evt = np.array([cats.get(e, np.nan) for e in m["ev_te"]], np.float32)

    Xo = build(Po, m["xy_tr"], m["img_tr"], evo, pc, args)
    Xt = build(Pt, m["xy_te"], m["img_te"], evt, pc, args)
    cat = [Xo.shape[1] - 1] if evo is not None else None

    def make():
        return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, l2_regularization=1.0,
                                              categorical_features=cat, random_state=args.seed)

    Ps = np.zeros((n, 4))
    for tr, va in GroupKFold(5).split(Xo, ytr, gtr):
        Ps[va] = make().fit(Xo[tr], ytr[tr]).predict_proba(Xo[va])
    Pst = make().fit(Xo, ytr).predict_proba(Xt)

    out = {"n_models": len(names), "candidates": {}}
    cands = {}
    for nm, A, B in (("mean", Po, Pt), ("context", Ps, Pst)):
        Lo, Lt = np.log(A + 1e-9), np.log(B + 1e-9)
        b, sc = tune_offsets(Lo, ytr, w, np.log(pc))
        pred = (Lt + b).argmax(1)
        cands[nm] = (sc, pred)
        out["candidates"][nm] = {"oof_f1": float(sc), "test_f1": float(f1_score(yte, pred, average="macro")),
                                 "per_class_f1": f1_score(yte, pred, average=None).round(4).tolist(),
                                 "offsets": (b - np.log(pc)).round(3).tolist()}
    best = max(cands, key=lambda k: cands[k][0])
    out["chosen_on_oof"] = best
    out["confusion"] = confusion_matrix(yte, cands[best][1]).tolist()
    for k, v in out["candidates"].items():
        print(f"  {k:8s} OOF {v['oof_f1']:.4f} | test {v['test_f1']:.4f} | per-class {v['per_class_f1']}"
              f"{'   <-- chosen' if k == best else ''}")
    json.dump(out, open(f"{args.search}/context_results.json", "w"), indent=2)
    np.save(f"{args.search}/context_test_pred.npy", cands[best][1])


if __name__ == "__main__":
    main()
