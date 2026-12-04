"""Explicabilité : cartes d'attention du jeton [CLS] du dernier bloc (DINO ViT)."""
from __future__ import annotations

import cv2
import numpy as np
import torch


@torch.no_grad()
def cls_attention_maps(backbone, x: torch.Tensor, patch: int = 16) -> np.ndarray:
    """Cartes (B x H x W, valeurs dans [0,1]) de l'attention [CLS] -> patchs, moyennée sur les têtes."""
    backbone.eval()
    attn = backbone.get_last_selfattention(x)  # (B, têtes, T, T) ; méthode du ViT DINO
    a = attn[:, :, 0, 1:].mean(1)
    g = x.shape[-1] // patch
    a = a.reshape(x.shape[0], g, g).float().cpu().numpy()
    a = np.stack([cv2.resize(m, (x.shape[-1], x.shape[-2]), interpolation=cv2.INTER_CUBIC) for m in a])
    a -= a.min((1, 2), keepdims=True)
    return a / (a.max((1, 2), keepdims=True) + 1e-8)


def overlay(img_rgb_u8: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpose une carte de chaleur [0,1] à une image RGB uint8."""
    h = cv2.resize((heat * 255).astype(np.uint8), (img_rgb_u8.shape[1], img_rgb_u8.shape[0]))
    color = cv2.cvtColor(cv2.applyColorMap(h, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (img_rgb_u8 * (1 - alpha) + color * alpha).astype(np.uint8)
