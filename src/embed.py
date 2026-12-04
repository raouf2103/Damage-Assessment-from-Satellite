"""Embeddings DINO gelés d'un bâtiment (avant/après) : [CLS, moyenne des patchs dans le masque] pour chaque date."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .features import pair_features  # noqa: F401  (ré-export)
from .train import CropDS, to_float


@torch.no_grad()
def extract_embeddings(model, P, idx, bs=256, num_workers=2, device=None) -> np.ndarray:
    """Retourne (N, 2, 2D) float16 : [:,0] = avant, [:,1] = après. `model` = SiameseViT (encodeur gelé suffit)."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for pre, post, mask, _ in DataLoader(CropDS(P, idx), batch_size=bs, shuffle=False, num_workers=num_workers):
        pre, post, mask = to_float(pre, post, mask, device)
        B = pre.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = model.encode(torch.cat([pre, post], 0), torch.cat([mask, mask], 0))
        out.append(torch.stack([f[:B], f[B:]], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)
