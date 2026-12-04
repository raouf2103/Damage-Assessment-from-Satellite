"""Calibration (température) et correction du décalage de prévalence (EM de Saerens et al., 2002)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    p = softmax(logits, T)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Température T minimisant la NLL sur un jeu de validation (T > 1 : adoucit une sur-confiance)."""
    res = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def class_priors(y: np.ndarray, k: int = 4) -> np.ndarray:
    return np.bincount(y, minlength=k) / len(y)


def adjust_priors(probs: np.ndarray, train_priors: np.ndarray, new_priors: np.ndarray) -> np.ndarray:
    """p'(y|x) proportionnel à p(y|x) * pi_new(y) / pi_train(y)."""
    adj = probs * (np.asarray(new_priors) / np.asarray(train_priors))
    return adj / adj.sum(1, keepdims=True)


def estimate_priors_em(probs: np.ndarray, train_priors: np.ndarray, n_iter: int = 200, tol: float = 1e-8) -> np.ndarray:
    """Estime les priors d'un jeu NON étiqueté par EM. Suppose des probabilités calibrées."""
    train_priors = np.asarray(train_priors, dtype=np.float64)
    pi = train_priors.copy()
    for _ in range(n_iter):
        new = adjust_priors(probs, train_priors, pi).mean(0)
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    return pi
