"""Label-free and few-label adaptation helpers for protocol B (numpy / scikit-learn only, no torch).

em_prior      Saerens et al. (2002) EM estimate of the class prior of an unlabeled target set, from the
              posteriors of a model trained under a known prior.
adjust        reweight posteriors for a new prior (optionally damped: weight = (target / train) ** damp).
metrics       macro-F1, per-class F1 and confusion matrix (same conventions as protocol_b_ft.py).
draw_labeled  pick N labeled target crops at random (what an analyst could label on a new event).
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

K = 4


def em_prior(P, train_prior, iters=200, tol=1e-7, floor=1e-3):
    """EM estimate of the target class prior.

    P: (n, K) posteriors p(y|x) of a model trained with class prior `train_prior`.
    floor: lower bound on every estimated prior so that no class is switched off completely.
    Needs reasonably calibrated posteriors; with overconfident ones the estimate drifts to the dominant class.
    """
    tp = np.asarray(train_prior, float)
    tp = tp / tp.sum()
    pt = tp.copy()
    for _ in range(iters):
        q = P * (pt / tp)
        q /= q.sum(1, keepdims=True)
        new = np.maximum(q.mean(0), floor)
        new /= new.sum()
        done = np.abs(new - pt).max() < tol
        pt = new
        if done:
            break
    return pt


def adjust(P, train_prior, target_prior, damp=1.0):
    """Posteriors for a target prior: p'(y|x) ~ p(y|x) * (target / train) ** damp, renormalised."""
    tp = np.asarray(train_prior, float)
    tp = tp / tp.sum()
    w = (np.asarray(target_prior, float) / tp) ** damp
    q = P * w
    return q / q.sum(1, keepdims=True)


def metrics(y, P):
    pred = P.argmax(1)
    labels = list(range(K))
    return {"macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "per_class_f1": f1_score(y, pred, average=None, labels=labels, zero_division=0).round(4).tolist(),
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}


def class_share(y):
    return (np.bincount(y, minlength=K) / max(len(y), 1))


def draw_labeled(pool, n, rng):
    """Random subset of `pool` (array of row ids) of size min(n, len(pool)), without replacement."""
    n = int(min(n, len(pool)))
    if n <= 0:
        return np.array([], dtype=pool.dtype)
    return rng.choice(pool, size=n, replace=False)
