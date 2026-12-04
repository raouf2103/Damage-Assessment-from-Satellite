"""Ensembles de modèles à partir de PROBABILITÉS sauvegardées (numpy pur, sans torch) : moyenne, sélection gloutonne, empilement, calibration.

Règle de rigueur : tout ce qui est « appris » (poids, sélection, température, méta-classifieur) l'est sur la VALIDATION ;
le test n'est lu que pour rapporter, et tous les candidats y sont rapportés (pas de choix a posteriori).
"""
from __future__ import annotations

import re

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .metrics import scores


def softmax(z, T: float = 1.0):
    z = np.asarray(z, float) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def family_of(name: str) -> str:
    """'vitS_s42' -> 'vitS' (le suffixe _s<graine> désigne une graine d'une même famille de modèles)."""
    m = re.match(r"^(.*)_s\d+$", name)
    return m.group(1) if m else name


def group_families(probs: dict) -> dict:
    """{nom: tableau} -> {famille: [noms]} pour les noms qui ont un suffixe de graine (>= 2 graines requises pour former une famille)."""
    fam: dict = {}
    for n in probs:
        fam.setdefault(family_of(n), []).append(n)
    return {f: sorted(v) for f, v in fam.items() if len(v) >= 2}


def mean_probs(plist):
    return np.mean([np.asarray(p, float) for p in plist], axis=0)


def fit_temperature(proba, y, lo: float = 0.3, hi: float = 5.0) -> float:
    """Température T minimisant la log-vraisemblance négative de softmax(log(p)/T) sur (proba, y) -> à ajuster sur la validation."""
    logp = np.log(np.clip(np.asarray(proba, float), 1e-12, 1.0))
    y = np.asarray(y)

    def nll(T):
        q = softmax(logp, T)
        return -np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1.0)).mean()

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def apply_temperature(proba, T: float):
    return softmax(np.log(np.clip(np.asarray(proba, float), 1e-12, 1.0)), T)


def greedy_ensemble(P: dict, y, max_iter: int = 12, metric: str = "macro_f1"):
    """Sélection gloutonne avec remise (Caruana et al. 2004) : à chaque pas on ajoute le modèle qui améliore le plus la moyenne.
    P : {nom: (N,K) probabilités de validation}. Retourne (poids normalisés {nom: w}, score de validation).
    Le score retourné est OPTIMISTE (la sélection s'est faite dessus) : voir cv_greedy_score pour une estimation honnête."""
    names, y = list(P), np.asarray(y)
    counts = {n: 0 for n in names}
    acc, total, best_score = None, 0, -1.0
    for _ in range(max_iter):
        cand = []
        for n in names:
            m = (P[n] if acc is None else (acc * total + P[n]) / (total + 1))
            cand.append((scores(y, m.argmax(1))[metric], n))
        sc, n = max(cand)
        if sc <= best_score and total >= 2:
            break
        best_score = max(best_score, sc)
        counts[n] += 1
        acc = P[n].astype(float) if acc is None else (acc * total + P[n]) / (total + 1)
        total += 1
    w = {n: c / total for n, c in counts.items() if c}
    return w, float(scores(y, weighted_probs(P, w).argmax(1))[metric])


def weighted_probs(P: dict, w: dict):
    return sum(w[n] * np.asarray(P[n], float) for n in w)


def cv_greedy_score(P: dict, y, groups, k: int = 5, max_iter: int = 12, metric: str = "macro_f1") -> float:
    """Estimation honnête de la sélection gloutonne : on sélectionne sur (k-1)/k des IMAGES de validation, on évalue sur le reste."""
    y, groups = np.asarray(y), np.asarray(groups)
    n_splits = min(k, len(np.unique(groups)))
    outs, ys = [], []
    for a, b in GroupKFold(n_splits=n_splits).split(y, y, groups):
        w, _ = greedy_ensemble({n: p[a] for n, p in P.items()}, y[a], max_iter, metric)
        outs.append(weighted_probs({n: p[b] for n, p in P.items()}, w)); ys.append(y[b])
    return float(scores(np.concatenate(ys), np.concatenate(outs).argmax(1))[metric])


def stack_features(P: dict, names):
    return np.concatenate([np.log(np.clip(np.asarray(P[n], float), 1e-6, 1.0)) for n in names], 1)


def fit_stacker(P_val: dict, y_val, groups_val, names=None, C: float = 0.5, k: int = 5):
    """Empilement (stacking) au niveau des modèles : régression logistique sur les log-probabilités concaténées.
    Retourne (méta-classifieur ajusté sur toute la validation, probabilités hors-échantillon de la validation par GroupKFold)."""
    names = list(names or P_val)
    X, y, groups = stack_features(P_val, names), np.asarray(y_val), np.asarray(groups_val)
    oof = np.zeros((len(y), 4))
    for a, b in GroupKFold(n_splits=min(k, len(np.unique(groups)))).split(X, y, groups):
        m = LogisticRegression(C=C, max_iter=500).fit(X[a], y[a])
        tmp = np.zeros((len(b), 4)); tmp[:, m.classes_] = m.predict_proba(X[b]); oof[b] = tmp
    meta = LogisticRegression(C=C, max_iter=500).fit(X, y)
    return meta, names, oof


def stacker_predict(meta, names, P: dict):
    return meta.predict_proba(stack_features(P, names))
