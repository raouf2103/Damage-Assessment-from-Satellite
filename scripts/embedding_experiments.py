"""Embedding experiments on the files written by scripts/extract_embeddings.py.

  stack      protocol A: logistic regression per encoder + XGBoost, grouped out-of-fold stacking,
             prior correction (target prior = official hold split), repeated over several seeds
  loeo       protocol B: leave-one-hurricane-out (LR and XGBoost, 3 seeds) trained on the other two
             hurricanes or on all other events, plus the in-event oracle
  retrieval  cosine retrieval (precision@k, mAP), balanced queries, same-event / other-event analysis

Usage (repo root):
  python scripts/embedding_experiments.py --emb /kaggle/working/emb_test --out results --only stack
  python scripts/embedding_experiments.py --emb /kaggle/working/emb_test --out results --only loeo
  python scripts/embedding_experiments.py --emb /kaggle/working/emb_test --out results --only retrieval
Each part writes its own JSON file in --out and can be run separately.
"""
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
HURR = ["hurricane-matthew", "hurricane-michael", "hurricane-harvey"]
HOLD = np.array([37971, 6338, 4605, 4223], float)   # official hold split, post-disaster class counts
HOLD = HOLD / HOLD.sum()
LABELS = [0, 1, 2, 3]
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"


def load(emb, split, arch):
    z = np.load(Path(emb) / f"{split}_{arch}.npz")
    pre, post = z["pre"].astype(np.float32), z["post"].astype(np.float32)
    return np.hstack([pre, post, post - pre]), z["y"].astype(int), z["image"], z["event"]


def macro(y, p):
    return float(f1_score(y, p, average="macro", labels=LABELS, zero_division=0))


def xgb_model(seed):
    return xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", device=DEVICE, random_state=seed)


def pca_fit(X, n, seed):
    return PCA(min(n, X.shape[1], X.shape[0]), random_state=seed).fit(X)


def mean_std(v):
    return dict(mean=float(np.mean(v)), std=float(np.std(v)), runs=[float(x) for x in v])


# ----------------------------------------------------------------------------- protocol A: stacking
def run_stack(a):
    archs, cs = a.archs, {x: (0.001 if "dino" in x else 0.01) for x in a.archs}
    feat, ytr, gtr, yte, evte = {}, None, None, None, None
    for arch in archs:
        Xtr, ytr, gtr, _ = load(a.emb, "train_bal", arch)
        Xte, yte, _, evte = load(a.emb, "test", arch)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        if Xtr.shape[1] > 2000:                      # wide encoders (resnet50): PCA-512
            p = pca_fit(Xtr, 512, 0)
            Xtr, Xte = p.transform(Xtr), p.transform(Xte)
        feat[arch] = (Xtr, Xte)
    prior_tr = np.bincount(ytr, minlength=4) / len(ytr)

    out = {"archs": archs, "seeds": a.seeds, "per_seed": []}
    for seed in a.seeds:
        t0 = time.time()
        bases = {f"lr_{x}": (*feat[x], lambda x=x: LogisticRegression(C=cs[x], max_iter=300, n_jobs=-1))
                 for x in archs}
        p0 = pca_fit(feat[archs[0]][0], 128, seed)
        bases["xgb_pca"] = (p0.transform(feat[archs[0]][0]), p0.transform(feat[archs[0]][1]),
                            lambda: xgb_model(seed))
        oof, tst, single = [], [], {}
        for name, (Xa, Xb, mk) in bases.items():
            o = np.zeros((len(ytr), 4))
            for tr, va in GroupKFold(5).split(Xa, ytr, gtr):
                o[va] = mk().fit(Xa[tr], ytr[tr]).predict_proba(Xa[va])
            t = mk().fit(Xa, ytr).predict_proba(Xb)
            single[name] = macro(yte, t.argmax(1)); oof.append(o); tst.append(t)
            print(f"[seed {seed}] {name}: test macro-F1 {single[name]:.4f}", flush=True)
        Z = lambda L: np.hstack([np.log(np.clip(p, 1e-6, 1)) for p in L])
        Pm = LogisticRegression(C=1.0, max_iter=500).fit(Z(oof), ytr).predict_proba(Z(tst))
        pred_raw, pred_cor = Pm.argmax(1), (Pm * HOLD / prior_tr).argmax(1)
        r = dict(seed=seed, base_models=single, stack_raw=macro(yte, pred_raw), stack_corrected=macro(yte, pred_cor),
                 per_class_f1_corrected=f1_score(yte, pred_cor, average=None, labels=LABELS, zero_division=0).round(4).tolist(),
                 confusion_corrected=confusion_matrix(yte, pred_cor, labels=LABELS).tolist(),
                 per_event_macro_f1={e: macro(yte[evte == e], pred_cor[evte == e])
                                     for e in sorted(set(evte)) if (evte == e).sum() >= 50})
        out["per_seed"].append(r)
        print(f"[seed {seed}] stack raw {r['stack_raw']:.4f} | corrected {r['stack_corrected']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    out["stack_raw"] = mean_std([r["stack_raw"] for r in out["per_seed"]])
    out["stack_corrected"] = mean_std([r["stack_corrected"] for r in out["per_seed"]])
    for name in out["per_seed"][0]["base_models"]:
        out[f"base_{name}"] = mean_std([r["base_models"][name] for r in out["per_seed"]])
    print("\nstack raw      %.4f +/- %.4f" % (out["stack_raw"]["mean"], out["stack_raw"]["std"]))
    print("stack corrected %.4f +/- %.4f" % (out["stack_corrected"]["mean"], out["stack_corrected"]["std"]))
    save(out, a.out, "embeddings_stack_seeds.json")


# ----------------------------------------------------------------------------- protocol B
def run_loeo(a):
    arch = a.archs[0]
    Xa, ya, ga, ea = load(a.emb, "train_bal", arch)
    Xb, yb, gb, eb = load(a.emb, "test", arch)
    X, y = np.vstack([Xa, Xb]), np.concatenate([ya, yb])
    ev, im = np.concatenate([ea, eb]), np.concatenate([ga, gb])
    is_test = np.concatenate([np.zeros(len(ya), bool), np.ones(len(yb), bool)])
    del Xa, Xb
    out = {"arch": arch, "seeds": a.seeds, "folds": {}}
    for train_on in ("hurricanes", "all"):
        for held in HURR:
            tr = (ev != held) if train_on == "all" else (np.isin(ev, HURR) & (ev != held))
            te = (ev == held) & is_test
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            lr = LogisticRegression(C=0.001, class_weight="balanced", max_iter=300, n_jobs=-1).fit(Xtr, y[tr])
            p = lr.predict(Xte)
            pca = pca_fit(Xtr, 128, 0)
            Ptr, Pte = pca.transform(Xtr), pca.transform(Xte)
            w = compute_sample_weight("balanced", y[tr])
            xs = [macro(y[te], xgb_model(s).fit(Ptr, y[tr], sample_weight=w).predict(Pte)) for s in a.seeds]
            r = dict(train_crops=int(tr.sum()), test_crops=int(te.sum()), test_class_counts=np.bincount(y[te], minlength=4).tolist(),
                     lr_macro_f1=macro(y[te], p),
                     lr_per_class_f1=f1_score(y[te], p, average=None, labels=LABELS, zero_division=0).round(4).tolist(),
                     lr_confusion=confusion_matrix(y[te], p, labels=LABELS).tolist(), xgb_macro_f1=mean_std(xs))
            out["folds"][f"{train_on}/{held}"] = r
            print(f"[train on {train_on}] {held}: LR {r['lr_macro_f1']:.3f} | XGB {np.mean(xs):.3f} +/- {np.std(xs):.3f}", flush=True)
    out["oracle_in_event"] = {}
    for held in HURR:                                  # in-event upper bound, grouped by image
        m = np.where(ev == held)[0]
        oof = np.zeros(len(m), int)
        for tr, va in GroupKFold(5).split(m, groups=im[m]):
            sc = StandardScaler().fit(X[m[tr]])
            lr = LogisticRegression(C=0.001, class_weight="balanced", max_iter=300, n_jobs=-1).fit(sc.transform(X[m[tr]]), y[m[tr]])
            oof[va] = lr.predict(sc.transform(X[m[va]]))
        t = is_test[m]
        out["oracle_in_event"][held] = macro(y[m][t], oof[t])
        print(f"[oracle] {held}: {out['oracle_in_event'][held]:.3f}", flush=True)
    for train_on in ("hurricanes", "all"):
        fl = [out["folds"][f"{train_on}/{h}"] for h in HURR]
        out[f"mean_lr_{train_on}"] = float(np.mean([f["lr_macro_f1"] for f in fl]))
        out[f"mean_xgb_{train_on}"] = float(np.mean([f["xgb_macro_f1"]["mean"] for f in fl]))
        print(f"mean over hurricanes, train on {train_on}: LR {out[f'mean_lr_{train_on}']:.3f} | XGB {out[f'mean_xgb_{train_on}']:.3f}")
    save(out, a.out, "embeddings_loeo.json")


# ----------------------------------------------------------------------------- retrieval
def retrieve(Xq, yq, eq, Xdb, ydb, edb, pool_mode, ks=(1, 5, 10, 20), bs=250):
    """Cosine retrieval; pool_mode: all | same (same event) | other (other events)."""
    pk = {k: [] for k in ks}; ap, chance = [], []
    for i in range(0, len(Xq), bs):
        s = Xq[i:i + bs] @ Xdb.T
        same = eq[i:i + bs, None] == edb[None, :]
        pool = np.ones_like(same) if pool_mode == "all" else (same if pool_mode == "same" else ~same)
        s = np.where(pool, s, -np.inf)
        idx = np.argsort(-s, axis=1)
        valid = np.take_along_axis(pool, idx, 1)
        rel = (ydb[idx] == yq[i:i + bs, None]) & valid
        cv, cr = valid.cumsum(1), rel.cumsum(1)
        for k in ks:
            pk[k].append(cr[:, k - 1] / np.maximum(cv[:, k - 1], 1))
        ap.append(((cr / np.maximum(cv, 1)) * rel).sum(1) / np.maximum(rel.sum(1), 1))
        chance.append(((ydb[None, :] == yq[i:i + bs, None]) & pool).sum(1) / np.maximum(pool.sum(1), 1))
    r = {f"P@{k}": float(np.concatenate(v).mean()) for k, v in pk.items()}
    r["mAP"] = float(np.concatenate(ap).mean()); r["chance"] = float(np.concatenate(chance).mean())
    return r


def run_retrieval(a):
    out = {}
    for arch in a.archs:
        Xtr, ytr, _, etr = load(a.emb, "train_bal", arch)
        Xte, yte, _, ete = load(a.emb, "test", arch)
        D = Xtr.shape[1] // 3
        views = {"post": slice(D, 2 * D), "diff": slice(2 * D, 3 * D), "concat": slice(0, 3 * D)}
        for mode, sl in views.items():
            A, B = Xtr[:, sl], Xte[:, sl]
            sc = StandardScaler().fit(A)
            A, B = sc.transform(A).astype(np.float32), sc.transform(B).astype(np.float32)
            A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
            B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-8
            pools = ["all"] + (["same", "other"] if mode == "concat" else [])
            res = {p: [] for p in pools}
            for seed in a.seeds:
                rng = np.random.default_rng(seed)
                qi = np.concatenate([rng.choice(np.where(yte == c)[0], min(a.queries, int((yte == c).sum())), replace=False)
                                     for c in range(4)])
                for p in pools:
                    res[p].append(retrieve(B[qi], yte[qi], ete[qi], A, ytr, etr, p))
            for p in pools:
                agg = {k: mean_std([r[k] for r in res[p]]) for k in res[p][0]}
                out[f"{arch}/{mode}/{p}"] = agg
                print(f"{arch} {mode} {p}: P@10 {agg['P@10']['mean']:.3f} +/- {agg['P@10']['std']:.3f} | "
                      f"mAP {agg['mAP']['mean']:.3f} | chance {agg['chance']['mean']:.3f}", flush=True)
    save(out, a.out, "embeddings_retrieval.json")


def save(obj, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(Path(out_dir) / name, "w"), indent=1)
    print(f"saved {out_dir}/{name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--archs", nargs="+", default=["dinov2_vits14", "resnet50"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--queries", type=int, default=1000, help="queries per class (retrieval)")
    ap.add_argument("--only", choices=["stack", "loeo", "retrieval", "all"], default="all")
    a = ap.parse_args()
    print("xgboost device:", DEVICE)
    if a.only in ("stack", "all"): run_stack(a)
    if a.only in ("loeo", "all"): run_loeo(a)
    if a.only in ("retrieval", "all"): run_retrieval(a)
