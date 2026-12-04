"""Perte pour classes ORDONNÉES : entropie croisée + distance de Earth-Mover (carrée) entre CDF."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalCELoss(nn.Module):
    """CE (avec lissage d'étiquettes) + lam * EMD^2 entre CDF prédite et CDF de la vraie classe.

    Confondre « aucun » avec « détruit » coûte plus cher que « mineur » avec « majeur »,
    ce qui reflète l'ordre naturel des niveaux de dégâts.
    """

    def __init__(self, n_classes: int = 4, lam: float = 1.0, label_smoothing: float = 0.0, class_weights=None):
        super().__init__()
        self.n_classes, self.lam, self.ls = n_classes, lam, label_smoothing
        self.register_buffer("w", None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32))
        self.register_buffer("ks", torch.arange(n_classes - 1).view(1, -1))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.w, label_smoothing=self.ls)
        if self.lam == 0:
            return ce
        cdf_p = logits.softmax(1).cumsum(1)[:, :-1]
        cdf_t = (self.ks >= target.view(-1, 1)).float()  # P(Y <= k) vaut 1 dès que k >= classe vraie
        emd = ((cdf_p - cdf_t) ** 2).sum(1).mean()
        return ce + self.lam * emd
