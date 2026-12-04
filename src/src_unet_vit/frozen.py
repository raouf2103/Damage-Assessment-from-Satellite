"""Baseline encodeur GELÉ : extraction d'embeddings + sonde linéaire (linear probing) sur GPU."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_class_weight

from .train import IMNET_MEAN, IMNET_STD, _autocast, to_tensor
from .utils import N_CLASSES


@torch.no_grad()
def extract_embeddings(backbone, imgs_u8, device, img_size: int = 224, batch_size: int = 256, bgr: bool = True, amp: bool = True):
    backbone.eval()
    mean = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(imgs_u8), batch_size):
        x = to_tensor(imgs_u8[i : i + batch_size], device, bgr)
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
        with _autocast(device, amp):
            f = backbone((x - mean) / std)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out)


def pair_features(e_pre: np.ndarray, e_post: np.ndarray) -> np.ndarray:
    return np.concatenate([e_pre, e_post, np.abs(e_post - e_pre)], axis=1).astype(np.float32)


class TorchLinearProbe(BaseEstimator, ClassifierMixin):
    """Régression softmax sur GPU, compatible scikit-learn. Standardisation apprise dans fit() (pas de fuite en CV)."""

    def __init__(self, lr=1e-3, weight_decay=1e-3, epochs=40, batch_size=1024, class_weight="balanced", seed=42, device=None):
        self.lr, self.weight_decay, self.epochs = lr, weight_decay, epochs
        self.batch_size, self.class_weight, self.seed, self.device = batch_size, class_weight, seed, device

    def fit(self, X, y):
        dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.classes_ = np.arange(N_CLASSES)
        X = np.asarray(X, dtype=np.float32)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-6
        Xt = torch.from_numpy((X - self.mu_) / self.sd_).to(dev)
        yt = torch.from_numpy(np.asarray(y)).long().to(dev)
        w = None
        if self.class_weight == "balanced":
            w = torch.tensor(compute_class_weight("balanced", classes=self.classes_, y=np.asarray(y)), dtype=torch.float32, device=dev)
        lin = nn.Linear(X.shape[1], N_CLASSES).to(dev)
        opt = torch.optim.AdamW(lin.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * int(np.ceil(len(Xt) / self.batch_size))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g).to(dev)
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i : i + self.batch_size]
                loss = F.cross_entropy(lin(Xt[idx]), yt[idx], weight=w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        self.W_ = lin.weight.detach().cpu().numpy().T.copy()
        self.b_ = lin.bias.detach().cpu().numpy().copy()
        return self

    def decision_function(self, X):
        return ((np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_) @ self.W_ + self.b_

    def predict_proba(self, X):
        z = self.decision_function(X)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.decision_function(X).argmax(1)
