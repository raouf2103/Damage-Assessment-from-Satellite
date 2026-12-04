"""Classical baseline: colour + LBP + HOG differences (before vs after) -> LinearSVC and Random Forest (OOB).

Needs the crop caches (python scripts/cache_crops.py --set train_bal / --set test) and data/index.csv.
Usage (repo root):  python scripts/baseline_classical.py --cache cache --seeds 0 1 2
Add --with-size to include the building size as a feature (to measure the size shortcut).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, INDEX_CSV
from src.cache_io import load_meta, iter_shards
from src.features import local_box, extract_batch


def build_features(cache, name, index_csv, with_size, n_jobs, feat_dir):
    set_dir = Path(cache) / name
    if not (set_dir / "meta.csv").exists():
        sys.exit(f"{set_dir}/meta.csv not found. Run: python scripts/cache_crops.py --set {name} --out {cache}")
    meta = load_meta(set_dir, index_csv)
    Path(feat_dir).mkdir(parents=True, exist_ok=True)
    out = Path(feat_dir) / f"features_{name}{'_size' if with_size else ''}.npy"
    if out.exists():
        return meta, np.load(out)
    boxes = np.array([local_box(*r) for r in meta[["x0", "y0", "x1", "y1"]].values])
    sides = (meta[["x1", "y1"]].values - meta[["x0", "y0"]].values).max(axis=1) if with_size else None
    X = [None] * len(meta)
    for rows, pre, post in iter_shards(set_dir, meta):
        chunks = np.array_split(np.arange(len(rows)), max(1, n_jobs) * 4)
        res = Parallel(n_jobs=n_jobs)(delayed(extract_batch)(
            pre[c], post[c], boxes[rows[c]], None if sides is None else sides[rows[c]]) for c in chunks if len(c))
        feats = np.vstack(res)
        for i, r in enumerate(rows):
            X[r] = feats[i]
        print(f"  {name}: shard done ({len(rows)} crops)", flush=True)
    X = np.stack(X)
    np.save(out, X)
    return meta, X


def evaluate(y, pred, events):
    labels = list(range(len(CLASSES)))
    res = dict(macro_f1=float(f1_score(y, pred, average="macro", labels=labels)),
               balanced_acc=float(balanced_accuracy_score(y, pred)),
               per_class_f1=dict(zip(CLASSES, map(float, f1_score(y, pred, average=None, labels=labels, zero_division=0)))),
               confusion=confusion_matrix(y, pred, labels=labels).tolist())
    res["per_event_macro_f1"] = {e: float(f1_score(y[events == e], pred[events == e], average="macro", labels=labels, zero_division=0))
                                 for e in sorted(set(events)) if (events == e).sum() >= 50}
    return res


def save_confusion(conf, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = np.array(conf, dtype=float); n = c / np.maximum(c.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.5)); ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{n[i, j]:.2f}\n({int(c[i, j])})", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache", help="folder with train_bal/ and test/ (can be read-only)")
    ap.add_argument("--feat-dir", default=None, help="where to write cached features (default: --cache)")
    ap.add_argument("--index", default=str(INDEX_CSV))
    ap.add_argument("--train-set", default="train_bal")
    ap.add_argument("--test-set", default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--with-size", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    tag = "_size" if a.with_size else ""

    print("features (cached after the first run)...")
    mtr, Xtr = build_features(a.cache, a.train_set, a.index, a.with_size, a.n_jobs, a.feat_dir or a.cache)
    mte, Xte = build_features(a.cache, a.test_set, a.index, a.with_size, a.n_jobs, a.feat_dir or a.cache)
    ktr, kte = mtr.keep.values, mte.keep.values
    Xtr, ytr = Xtr[ktr], mtr.y.values[ktr]
    Xte, yte, ev = Xte[kte], mte.y.values[kte], mte.event.values[kte]
    print(f"train {Xtr.shape} (black crops dropped: {(~ktr).sum()}) | test {Xte.shape} (dropped: {(~kte).sum()})")
    print("test class share:", {c: round(float(v), 3) for c, v in zip(CLASSES, np.bincount(yte, minlength=4) / len(yte))})

    results = {"majority_class": evaluate(yte, np.zeros_like(yte), ev)}
    print(f"[majority class] macro-F1 {results['majority_class']['macro_f1']:.4f}")

    svm = make_pipeline(StandardScaler(), LinearSVC(C=0.1, dual=False, max_iter=5000)).fit(Xtr, ytr)
    results["linear_svm"] = evaluate(yte, svm.predict(Xte), ev)
    print(f"[LinearSVC] macro-F1 {results['linear_svm']['macro_f1']:.4f}")

    rf_runs = []
    for s in a.seeds:
        rf = RandomForestClassifier(n_estimators=a.n_estimators, min_samples_leaf=2, n_jobs=a.n_jobs,
                                    oob_score=True, random_state=s).fit(Xtr, ytr)
        r = evaluate(yte, rf.predict(Xte), ev); r["oob_error"] = float(1 - rf.oob_score_); r["seed"] = s
        rf_runs.append(r)
        print(f"[RandomForest seed {s}] macro-F1 {r['macro_f1']:.4f} | OOB error {r['oob_error']:.4f}")
    f1s = [r["macro_f1"] for r in rf_runs]
    results["random_forest"] = dict(macro_f1_mean=float(np.mean(f1s)), macro_f1_std=float(np.std(f1s)), runs=rf_runs)
    print(f"[RandomForest] macro-F1 {np.mean(f1s):.4f} +/- {np.std(f1s):.4f} over {len(f1s)} seeds")
    print("per-class F1 (seed %d):" % rf_runs[0]["seed"], {k: round(v, 3) for k, v in rf_runs[0]["per_class_f1"].items()})
    print("per-event macro-F1 (seed %d):" % rf_runs[0]["seed"], {k: round(v, 3) for k, v in rf_runs[0]["per_event_macro_f1"].items()})
    print("confusion (rows = true):\n", np.array(rf_runs[0]["confusion"]))

    json.dump(results, open(Path(a.out) / f"baseline_classical{tag}.json", "w"), indent=1)
    save_confusion(rf_runs[0]["confusion"], Path(a.out) / f"baseline_rf_confusion{tag}.png", "Random Forest, classical features")
    save_confusion(results["linear_svm"]["confusion"], Path(a.out) / f"baseline_svm_confusion{tag}.png", "LinearSVC, classical features")
    print(f"saved results/{Path(a.out).name}: baseline_classical{tag}.json + 2 confusion matrices")
