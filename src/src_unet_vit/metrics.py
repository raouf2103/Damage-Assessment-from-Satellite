"""Métriques d'évaluation (NumPy / scikit-learn uniquement) : macro-F1, bootstrap, risque-couverture."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
)

from .utils import CLASS_NAMES, N_CLASSES


def confusion(y: np.ndarray, p: np.ndarray, k: int = N_CLASSES) -> np.ndarray:
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.int64)
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def macro_f1_from_cm(cm: np.ndarray, balanced: bool = False) -> float:
    """Macro-F1 depuis une matrice de confusion.

    balanced=True normalise chaque ligne : équivaut à évaluer sous des priors de classes UNIFORMES,
    ce qui rend comparables une validation équilibrée et un test déséquilibré.
    """
    cm = cm.astype(float)
    if balanced:
        rs = cm.sum(1, keepdims=True)
        cm = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)))


def balanced_acc_from_cm(cm: np.ndarray) -> float:
    cm = cm.astype(float)
    rs = cm.sum(1)
    return float(np.mean(np.divide(np.diag(cm), rs, out=np.zeros_like(rs), where=rs > 0)))


_METRICS = {
    "macro_f1": lambda cm: macro_f1_from_cm(cm),
    "macro_f1_balanced": lambda cm: macro_f1_from_cm(cm, balanced=True),
    "balanced_acc": balanced_acc_from_cm,
}


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    cm = confusion(y, p)
    return {
        "macro_f1": float(f1_score(y, p, average="macro", labels=range(N_CLASSES), zero_division=0)),
        "macro_f1_balanced": macro_f1_from_cm(cm, balanced=True),
        "balanced_acc": float(balanced_accuracy_score(y, p)),
        "accuracy": float(accuracy_score(y, p)),
        "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
        "mcc": float(matthews_corrcoef(y, p)),
        "per_class_f1": dict(zip(CLASS_NAMES, f1_score(y, p, labels=range(N_CLASSES), average=None, zero_division=0).tolist())),
    }


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def bootstrap_ci(y, p, metric: str = "macro_f1", n: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Intervalle de confiance bootstrap (percentiles) d'une métrique."""
    fn = _METRICS[metric]
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.int64)
    code, N = y * N_CLASSES + p, len(y)
    vals = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, N, N)
        vals[b] = fn(np.bincount(code[idx], minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap(y, pred_a, pred_b, metric: str = "macro_f1", n: int = 1000, seed: int = 42) -> dict:
    """Différence métrique(A) - métrique(B) sur des rééchantillons COMMUNS (test apparié)."""
    fn = _METRICS[metric]
    rng = np.random.default_rng(seed)
    y, pa, pb = (np.asarray(v, dtype=np.int64) for v in (y, pred_a, pred_b))
    ca, cb, N = y * N_CLASSES + pa, y * N_CLASSES + pb, len(y)
    d = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, N, N)
        ma = fn(np.bincount(ca[idx], minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES))
        mb = fn(np.bincount(cb[idx], minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES))
        d[b] = ma - mb
    point = fn(confusion(y, pa)) - fn(confusion(y, pb))
    p_value = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(point), "ci95": (float(lo), float(hi)), "p_value": float(p_value)}


def risk_coverage(probs: np.ndarray, y: np.ndarray):
    """Courbe risque-couverture : on garde les prédictions les plus confiantes d'abord.

    Retourne (couverture, risque=taux d'erreur sur le sous-ensemble gardé, AURC).
    """
    order = np.argsort(-probs.max(1), kind="stable")
    correct = (probs.argmax(1) == y)[order]
    n = len(y)
    kept = np.arange(1, n + 1)
    risk = 1.0 - np.cumsum(correct) / kept
    return kept / n, risk, float(risk.mean())


def selective_table(probs: np.ndarray, y: np.ndarray, coverages=(1.0, 0.9, 0.8, 0.7, 0.5)) -> list[dict]:
    order = np.argsort(-probs.max(1), kind="stable")
    pred = probs.argmax(1)
    rows = []
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        idx = order[:k]
        cm = confusion(y[idx], pred[idx])
        rows.append({
            "couverture": c,
            "n": k,
            "accuracy": float(np.trace(cm) / cm.sum()),
            "balanced_acc": balanced_acc_from_cm(cm),
            "macro_f1": macro_f1_from_cm(cm),
            "macro_f1_balanced": macro_f1_from_cm(cm, balanced=True),
        })
    return rows
