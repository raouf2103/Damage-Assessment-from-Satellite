"""Protocol B (leave-one-hurricane-out) for the classical baseline: colour + LBP + HOG differences.

Trains on the other two hurricanes (or on all other events with --train-on all) using the crops
from both train_bal and test, and evaluates on the held-out hurricane's test-split crops.
Usage (repo root):  python scripts/baseline_loeo.py --cache cache --seeds 0 1 2
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_classical import build_features, evaluate, save_confusion
from src.config import CLASSES, INDEX_CSV

HURR = ["hurricane-matthew", "hurricane-michael", "hurricane-harvey"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--index", default=str(INDEX_CSV))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--with-size", action="store_true")
    ap.add_argument("--train-on", choices=["hurricanes", "all"], default="hurricanes")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    tag = ("_size" if a.with_size else "") + ("_all" if a.train_on == "all" else "")

    print("features (cached after the first run)...")
    mtr, Xtr = build_features(a.cache, "train_bal", a.index, a.with_size, a.n_jobs)
    mte, Xte = build_features(a.cache, "test", a.index, a.with_size, a.n_jobs)
    ktr, kte = mtr.keep.values, mte.keep.values
    X = np.vstack([Xtr[ktr], Xte[kte]])
    y = np.concatenate([mtr.y.values[ktr], mte.y.values[kte]])
    ev = np.concatenate([mtr.event.values[ktr], mte.event.values[kte]])
    is_test = np.concatenate([np.zeros(ktr.sum(), bool), np.ones(kte.sum(), bool)])
    print("pooled:", X.shape)

    results = {}
    for held in HURR:
        tr = (ev != held) if a.train_on == "all" else (np.isin(ev, HURR) & (ev != held))
        te = (ev == held) & is_test
        print(f"\n=== held out: {held} | train {tr.sum()} crops | test {te.sum()} crops", flush=True)
        print("test class counts:", np.bincount(y[te], minlength=4))

        svm = make_pipeline(StandardScaler(), LinearSVC(C=0.1, dual=False, max_iter=5000,
                            class_weight="balanced")).fit(X[tr], y[tr])
        r_svm = evaluate(y[te], svm.predict(X[te]), ev[te])
        print(f"[LinearSVC] macro-F1 {r_svm['macro_f1']:.4f}", flush=True)

        runs = []
        for s in a.seeds:
            rf = RandomForestClassifier(n_estimators=a.n_estimators, min_samples_leaf=2, n_jobs=a.n_jobs,
                                        class_weight="balanced_subsample", random_state=s).fit(X[tr], y[tr])
            r = evaluate(y[te], rf.predict(X[te]), ev[te]); r["seed"] = s
            runs.append(r)
            print(f"[RF seed {s}] macro-F1 {r['macro_f1']:.4f}", flush=True)
        f1s = [r["macro_f1"] for r in runs]
        print(f"[RF] macro-F1 {np.mean(f1s):.4f} +/- {np.std(f1s):.4f} | "
              f"per-class F1 (seed {runs[0]['seed']}): "
              f"{ {k: round(v, 3) for k, v in runs[0]['per_class_f1'].items()} }")
        print("confusion (rows = true):\n", np.array(runs[0]["confusion"]))
        results[held] = dict(linear_svm=r_svm, random_forest=dict(
            macro_f1_mean=float(np.mean(f1s)), macro_f1_std=float(np.std(f1s)), runs=runs))
        save_confusion(runs[0]["confusion"], Path(a.out) / f"loeo_rf_confusion_{held}{tag}.png",
                       f"RF classical, held out {held}")

    print("\n--- mean over the 3 held-out hurricanes ---")
    for k in ("linear_svm", "random_forest"):
        v = [results[h][k]["macro_f1"] if k == "linear_svm" else results[h][k]["macro_f1_mean"] for h in HURR]
        results[f"mean_{k}"] = float(np.mean(v))
        print(k, round(float(np.mean(v)), 4), [round(float(x), 3) for x in v])
    json.dump(results, open(Path(a.out) / f"baseline_loeo{tag}.json", "w"), indent=1)
    print(f"saved {a.out}/baseline_loeo{tag}.json")
