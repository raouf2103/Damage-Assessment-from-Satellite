"""Généralisation à une catastrophe inconnue : validation « leave-one-disaster-out » (LODO)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score


def leave_one_disaster_out(X: np.ndarray, y: np.ndarray, disasters: np.ndarray, probe_factory, min_n: int = 300, log=None) -> pd.DataFrame:
    """Pour chaque catastrophe : entraîne sur toutes les AUTRES, évalue sur celle-ci.

    Le macro-F1 est calculé sur les classes présentes dans la catastrophe testée (certaines n'ont pas de `minor`,
    par exemple), pour ne pas pénaliser artificiellement l'absence d'une classe.
    """
    disasters, rows = np.asarray(disasters), []
    for d in sorted(set(disasters.tolist())):
        te = disasters == d
        if te.sum() < min_n or te.all():
            continue
        pred = probe_factory().fit(X[~te], y[~te]).predict(X[te])
        yt = y[te]
        rows.append({"catastrophe": d, "n": int(te.sum()), "classes_presentes": int(len(np.unique(yt))),
                     "macro_f1": float(f1_score(yt, pred, labels=np.unique(yt), average="macro", zero_division=0)),
                     "balanced_acc": float(balanced_accuracy_score(yt, pred)), "qwk": float(cohen_kappa_score(yt, pred, weights="quadratic"))})
        if log:
            log(f"LODO {d:28s} n={te.sum():6d} bal.acc={rows[-1]['balanced_acc']:.3f}")
    return pd.DataFrame(rows)
