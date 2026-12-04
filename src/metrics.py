"""Métriques : macro-F1, rapport par classe, matrice de confusion, kappa quadratique (ordinal), IC bootstrap par image."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score)

from .config import CLASSES, N_CLASSES


def scores(y, p) -> dict:
    return {"macro_f1": f1_score(y, p, average="macro", labels=range(N_CLASSES), zero_division=0),
            "bal_acc": balanced_accuracy_score(y, p),
            "acc": float((np.asarray(y) == np.asarray(p)).mean()),
            "qwk": cohen_kappa_score(y, p, weights="quadratic", labels=list(range(N_CLASSES)))}


def per_class(y, p) -> pd.DataFrame:
    r = classification_report(y, p, labels=range(N_CLASSES), target_names=CLASSES, output_dict=True, zero_division=0)
    return pd.DataFrame(r).T.loc[CLASSES + ["macro avg"], ["precision", "recall", "f1-score", "support"]]


def conf(y, p, normalize=True) -> np.ndarray:
    return confusion_matrix(y, p, labels=range(N_CLASSES), normalize="true" if normalize else None)


def bootstrap_ci(y, p, groups, n=300, seed=0, metric="macro_f1"):
    """Intervalle de confiance à 95 % en rééchantillonnant les IMAGES (groupes), pas les bâtiments."""
    rng = np.random.default_rng(seed)
    y, p, groups = map(np.asarray, (y, p, groups))
    ug = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        ids = np.concatenate([members[g] for g in rng.choice(ug, len(ug))])
        vals.append(scores(y[ids], p[ids])[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def by_group(y, p, groups, min_n=50) -> pd.DataFrame:
    rows = []
    for g in np.unique(groups):
        m = np.asarray(groups) == g
        if m.sum() >= min_n:
            s = scores(np.asarray(y)[m], np.asarray(p)[m]); rows.append({"groupe": g, "n": int(m.sum()), **s})
    return pd.DataFrame(rows).sort_values("macro_f1")


def macro_f1_uniform(y, p) -> float:
    """macro-F1 si les 4 classes avaient le même poids (priors uniformes) : comparable entre un test naturel et un jeu équilibré."""
    y, p = np.asarray(y), np.asarray(p)
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = 1.0 / np.maximum(cnt[y], 1.0)
    return float(f1_score(y, p, average="macro", labels=range(N_CLASSES), sample_weight=w, zero_division=0))


def ece(proba, y, n_bins: int = 15) -> float:
    """Erreur de calibration attendue (ECE) sur la confiance maximale : 0 = probabilités parfaitement calibrées."""
    proba, y = np.asarray(proba), np.asarray(y)
    conf, pred = proba.max(1), proba.argmax(1)
    edges, tot = np.linspace(0, 1, n_bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


def paired_bootstrap(y, p1, p2, groups, n=300, seed=0, metric="macro_f1"):
    """Différence de métrique (modèle 1 - modèle 2) sur les MÊMES images rééchantillonnées : IC95 % et p-valeur bilatérale approchée.
    Si l'IC contient 0, la différence n'est pas statistiquement établie."""
    rng = np.random.default_rng(seed)
    y, p1, p2, groups = map(np.asarray, (y, p1, p2, groups))
    ug = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ug}
    f = (lambda a, b: macro_f1_uniform(a, b)) if metric == "macro_f1_uniform" else (lambda a, b: scores(a, b)[metric])
    diffs = []
    for _ in range(n):
        ids = np.concatenate([members[g] for g in rng.choice(ug, len(ug))])
        diffs.append(f(y[ids], p1[ids]) - f(y[ids], p2[ids]))
    diffs = np.array(diffs)
    d0 = f(y, p1) - f(y, p2)
    pval = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"diff": float(d0), "ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))), "p_value": pval}
