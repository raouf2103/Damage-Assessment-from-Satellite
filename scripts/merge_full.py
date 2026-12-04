#!/usr/bin/env python
"""
merge_full.py - ensemble of already-trained members from the saved fold probabilities. CPU only, no GPU quota.

A member is "tag:cid" = the model `cid` trained by train_full(_v2).py with --tag <tag>, e.g.
    full:c6dfc61b   (level 3 DINOv2-S)      full:c5e44bee (level 3 ConvNeXt-FPN)
    long:c6dfc61b   (2x steps)              seed1:c6dfc61b, seed1:c5e44bee, dinob:b36742b3 ...
Files read: <results>/<tag>/probs/<cid>_<tag>_a50_f<k>.npz  (val_idx, val_proba, test_proba, folds 0-4)

What it does (nothing is selected on the test set)
  1. out-of-fold (OOF) macro-F1 and test macro-F1 of every member alone (prior-corrected)
  2. every subset of members is scored on OOF (reweighted to the hold class mix); the best subset on OOF is kept
  3. prior correction vs OOF-tuned class offsets: again chosen on OOF only
  4. the test set is read once for the chosen configuration; paired image-level bootstrap vs --old-pred

Example (repo root, after `git pull`):
  python scripts/merge_full.py --results results --members full:c6dfc61b full:c5e44bee long:c6dfc61b \
      --train-meta results/full/full_train_meta.csv --test-meta <cache>/test/meta.csv \
      --old-pred results/full/full_test_pred.npy
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HOLD = np.array([37971, 6338, 4605, 4223], float)  # official hold class counts (prior only)


def label_of(s):
    s = str(s).lower()
    if "minor" in s:
        return 1
    if "major" in s:
        return 2
    if "destroy" in s:
        return 3
    if s.startswith("no"):
        return 0
    return -1


def macro(y, p, w=None):
    return f1_score(y, p, average="macro", sample_weight=w)


def tune_offsets(L, y, w, b0):
    score = lambda b: macro(y, (L + b).argmax(1), w)
    b, grid = b0.copy(), np.linspace(-1.5, 1.5, 31)
    for _ in range(3):
        for k in (1, 2, 3):
            best = max((score(np.where(np.arange(4) == k, b + d, b)), d) for d in grid)
            b[k] += best[1]
    return b, score(b)


def load_member(res, spec, alpha, n_tr, n_te):
    tag, cid = spec.split(":")
    oof = np.zeros((n_tr, 4), np.float32)
    tst = np.zeros((n_te, 4), np.float32)
    seen = np.zeros(n_tr, bool)
    for f in range(5):
        p = f"{res}/{tag}/probs/{cid}_{tag}_a{int(alpha * 100)}_f{f}.npz"
        if not os.path.exists(p):
            raise SystemExit(f"missing {p} (member {spec} needs all 5 folds; did the job finish and push?)")
        z = np.load(p)
        oof[z["val_idx"]] = z["val_proba"]
        seen[z["val_idx"]] = True
        tst += z["test_proba"] / 5
    assert seen.all(), f"{spec}: OOF does not cover all training rows"
    return oof, tst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--train-meta", required=True, help="full_train_meta.csv written by train_full (row order = OOF order)")
    ap.add_argument("--member-meta", nargs="*", default=[],
                    help="tag=path of a different full_train_meta.csv for members of that tag (e.g. full_cb=results/full_cb/full_train_meta.csv); "
                         "members are then aligned on the buildings (uid) present in all metas")
    ap.add_argument("--test-meta", required=True, help="<cache>/test/meta.csv")
    ap.add_argument("--old-pred", default=None, help="test predictions to compare against (paired bootstrap)")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", default="merge_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    metas = {"*": pd.read_csv(a.train_meta)}
    for spec in a.member_meta:
        t, p = spec.split("=", 1)
        metas[t] = pd.read_csv(p)
    meta_of = lambda m: metas.get(m.split(":")[0], metas["*"])
    common = set(meta_of(a.members[0]).uid)
    for m in a.members[1:]:
        common &= set(meta_of(m).uid)
    tm = meta_of(a.members[0])
    tm = tm[tm.uid.isin(common)].reset_index(drop=True)  # reference rows (order of the first member's meta)
    y = np.array([label_of(s) for s in tm.subtype])
    te = pd.read_csv(a.test_meta)
    keep = ~((te.black_pre > 0.05) | (te.black_post > 0.05)).values & (np.array([label_of(s) for s in te.subtype]) >= 0)
    yte = np.array([label_of(s) for s in te.subtype])[keep]
    gte = te.image.astype(str).values[keep]
    evte = te.event.astype(str).values[keep]
    print(f"reference train rows {len(y)} (buildings common to all members) | test rows {len(yte)} | members {a.members}")

    M = []
    for m in a.members:
        mm = meta_of(m)
        o, t = load_member(a.results, m, a.alpha, len(mm), len(yte))
        pos = pd.Index(mm.uid).get_indexer(tm.uid)
        assert (pos >= 0).all()
        M.append((o[pos], t))
    hold = HOLD / HOLD.sum()
    w = (hold / (np.bincount(y, minlength=4) / len(y)))[y]  # OOF rows -> hold class mix
    cnt = np.bincount(y, minlength=4).astype(float)
    p_eff = cnt ** (1 - a.alpha)
    p_eff /= p_eff.sum()
    lpc = np.log(hold / p_eff)  # prior correction for sqrt-balanced training
    lg = lambda p: np.log(p + 1e-9)

    print("\n-- single members (prior-corrected) --")
    print(f"{'member':20s} {'OOF':>7s} {'test':>7s}")
    for m, (o, t) in zip(a.members, M):
        print(f"{m:20s} {macro(y, (lg(o) + lpc).argmax(1), w):7.4f} {macro(yte, (lg(t) + lpc).argmax(1)):7.4f}")

    print("\n-- subsets ranked by OOF (test shown for monitoring only) --")
    rows = []
    for r in range(1, len(M) + 1):
        for sub in itertools.combinations(range(len(M)), r):
            o = lg(np.mean([M[i][0] for i in sub], 0))
            rows.append((macro(y, (o + lpc).argmax(1), w), sub))
    rows.sort(key=lambda t: -t[0])
    for s, sub in rows[:8]:
        t = lg(np.mean([M[i][1] for i in sub], 0))
        print(f"  OOF {s:.4f} | test {macro(yte, (t + lpc).argmax(1)):.4f} | {[a.members[i] for i in sub]}")
    best_sub = rows[0][1]
    all_sub = tuple(range(len(M)))
    print(f"chosen on OOF: {[a.members[i] for i in best_sub]}")

    Lo = lg(np.mean([M[i][0] for i in best_sub], 0))
    Lt = lg(np.mean([M[i][1] for i in best_sub], 0))
    b, sc = tune_offsets(Lo, y, w, lpc)
    cands = {"prior": (macro(y, (Lo + lpc).argmax(1), w), (Lt + lpc).argmax(1), None),
             "tuned": (sc, (Lt + b).argmax(1), (b - lpc).round(3).tolist())}
    pick = max(cands, key=lambda k: cands[k][0])
    print("\ncandidate | OOF | test (monitoring)")
    for k, (s, pred, off) in cands.items():
        print(f"  {k:6s} {s:.4f} | {macro(yte, pred):.4f}{'   <-- chosen' if k == pick else ''}")
    pred = cands[pick][1]

    res = {"members": [a.members[i] for i in best_sub], "all_members": a.members, "chosen_on_oof": pick,
           "oof_f1": float(cands[pick][0]), "test_macro_f1": float(macro(yte, pred)),
           "per_class_f1": f1_score(yte, pred, average=None).round(4).tolist(),
           "confusion": confusion_matrix(yte, pred).tolist(), "offsets": cands[pick][2],
           "per_event_macro_f1": {e: float(macro(yte[evte == e], pred[evte == e]))
                                  for e in np.unique(evte) if (evte == e).sum() > 50}}
    print(f"\nFINAL test macro-F1 {res['test_macro_f1']:.4f} | per-class {res['per_class_f1']}")
    print(np.array(res["confusion"]))

    if a.old_pred and os.path.exists(a.old_pred):
        old = np.load(a.old_pred)
        u, inv = np.unique(gte, return_inverse=True)
        by = [np.flatnonzero(inv == i) for i in range(len(u))]
        rng, d = np.random.default_rng(0), []
        for _ in range(1000):
            s = np.concatenate([by[i] for i in rng.integers(0, len(u), len(u))])
            d.append(macro(yte[s], pred[s]) - macro(yte[s], old[s]))
        d = np.array(d)
        res["vs_old"] = {"old_test_f1": float(macro(yte, old)), "diff_mean": float(d.mean()),
                         "ci95": np.percentile(d, [2.5, 97.5]).tolist(), "p_better": float((d > 0).mean())}
        v = res["vs_old"]
        print(f"\nvs old predictions ({v['old_test_f1']:.4f}): diff {v['diff_mean']:+.4f} | "
              f"95% CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | P(better) {v['p_better']:.2f}")
        print("(the interval covers test-set sampling only, not training randomness)")
    json.dump(res, open(f"{a.out}/merge_results.json", "w"), indent=2)
    np.save(f"{a.out}/merge_test_pred.npy", pred)


if __name__ == "__main__":
    main()
