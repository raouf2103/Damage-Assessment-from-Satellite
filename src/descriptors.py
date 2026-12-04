"""Descripteurs classiques (baseline) calculés sur les vignettes avant/après, à l'intérieur du masque du bâtiment."""
from __future__ import annotations

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern

_HOG = cv2.HOGDescriptor((64, 64), (32, 32), (16, 16), (16, 16), 9)
_LBP_BINS = 10


def _stats(x, m):
    v = x[m]
    return [v.mean(0), v.std(0)] if v.size else [np.zeros(x.shape[-1] if x.ndim == 3 else 1)] * 2


def describe_one(pre, post, mask):
    """pre/post : S x S x 3 uint8 RGB ; mask : S x S uint8. Retourne un vecteur float32."""
    m = mask > 127
    if m.sum() < 10:
        m = np.ones_like(m)
    f = []
    a, b = pre.astype(np.float32), post.astype(np.float32)
    # 1) couleur : moyenne/écart-type dans le masque (avant, après, différence) + HSV
    for img in (a, b, b - a):
        f += [s.ravel() for s in _stats(img, m)]
    ha, hb = (cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32) for x in (pre, post))
    f += [(_stats(hb, m)[0] - _stats(ha, m)[0]).ravel()]
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (pre, post))
    d = np.abs(gb.astype(np.float32) - ga.astype(np.float32))
    f += [np.histogram(d[m], bins=16, range=(0, 128))[0] / m.sum()]               # histogramme de |différence|
    # 2) corrélation et texture
    va, vb = ga[m].astype(np.float32), gb[m].astype(np.float32)
    f += [np.array([np.corrcoef(va, vb)[0, 1] if va.std() > 1e-3 and vb.std() > 1e-3 else 0.0])]
    for g in (ga, gb):
        lap = cv2.Laplacian(g, cv2.CV_32F)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        edges = cv2.Canny(g, 60, 140) > 0
        f += [np.array([lap[m].var(), np.hypot(gx, gy)[m].mean(), edges[m].mean()])]
    g64a, g64b = cv2.resize(ga, (64, 64), interpolation=cv2.INTER_AREA), cv2.resize(gb, (64, 64), interpolation=cv2.INTER_AREA)
    m64 = cv2.resize(m.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0
    lb = []
    for g in (g64a, g64b):
        l = local_binary_pattern(g, 8, 1, "uniform")
        lb.append(np.histogram(l[m64] if m64.any() else l, bins=_LBP_BINS, range=(0, _LBP_BINS))[0].astype(np.float32))
        lb[-1] /= max(lb[-1].sum(), 1.0)
    f += [lb[1] - lb[0]]
    # 3) HOG de l'après et différence HOG après - avant
    ha_ = _HOG.compute(g64a).ravel(); hb_ = _HOG.compute(g64b).ravel()
    f += [hb_, hb_ - ha_]
    return np.concatenate([np.asarray(x, np.float32).ravel() for x in f])


def _chunk(pre, post, mask):
    return np.stack([describe_one(pre[i], post[i], mask[i]) for i in range(len(pre))])


def describe(pre, post, mask, idx=None, n_jobs: int = -1, chunk: int = 512) -> np.ndarray:
    """Descripteurs pour les vignettes `idx` (memmap accepté). Retourne (N, D) float32."""
    idx = np.arange(len(pre)) if idx is None else np.asarray(idx)
    parts = [idx[i:i + chunk] for i in range(0, len(idx), chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(_chunk)(pre[p], post[p], mask[p]) for p in parts)
    return np.concatenate(res).astype(np.float32)


FEATURE_GROUPS = [("couleur RGB (moy./écart-type avant, après, diff.)", 18), ("HSV diff.", 3), ("histogramme |diff.|", 16),
                  ("corrélation avant/après", 1), ("texture (Laplacien, gradient, contours)", 6), ("LBP diff.", 10),
                  ("HOG après", 324), ("HOG diff.", 324)]


def group_importance(importances: np.ndarray) -> list[tuple[str, float]]:
    """Somme des importances de variables par famille de descripteurs."""
    out, i = [], 0
    for name, n in FEATURE_GROUPS:
        out.append((name, float(importances[i:i + n].sum()))); i += n
    return out
