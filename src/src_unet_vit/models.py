"""Modèle siamois ViT (DINO ViT-S/16) : encodeur partagé avant/après + tête de comparaison."""
from __future__ import annotations

import torch
import torch.nn as nn


ARCHS = {"vits16": "dino_vits16", "vitb16": "dino_vitb16"}


def load_dino(arch: str = "vits16", pretrained: bool = True) -> nn.Module:
    """DINO ViT (auto-supervisé, Caron et al. 2021) via torch.hub (Internet requis si pretrained=True)."""
    if arch not in ARCHS:
        raise ValueError(f"Architecture inconnue : {arch} (choix : {sorted(ARCHS)})")
    return torch.hub.load("facebookresearch/dino:main", ARCHS[arch], pretrained=pretrained)


def load_dino_vits16(pretrained: bool = True) -> nn.Module:
    return load_dino("vits16", pretrained)


class SiameseViT(nn.Module):
    """f(avant), f(après) -> [fa, fb, fb - fa, |fb - fa|] -> MLP -> logits (4 classes)."""

    def __init__(self, backbone: nn.Module, n_classes: int = 4, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        d = backbone.embed_dim
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d), nn.Linear(4 * d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        )

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        b = pre.shape[0]
        f = self.backbone(torch.cat([pre, post], 0))  # un seul passage : poids partagés
        fa, fb = f[:b], f[b:]
        d = fb - fa
        return self.head(torch.cat([fa, fb, d, d.abs()], 1))


def build_siamese(pretrained: bool = True, n_classes: int = 4, arch: str = "vits16") -> SiameseViT:
    return SiameseViT(load_dino(arch, pretrained), n_classes=n_classes)


def layerwise_param_groups(model: SiameseViT, lr: float, head_lr: float, weight_decay: float,
                           layer_decay: float, n_freeze_blocks: int) -> list[dict]:
    """Groupes d'optimisation avec décroissance du taux d'apprentissage par couche (LLRD).

    Les couches basses (patch embedding + n_freeze_blocks premiers blocs) sont gelées ;
    plus un bloc est profond, plus son lr est proche de `lr`. Pas de weight decay sur biais/normes.
    """
    n = len(model.backbone.blocks)

    def layer_id(name: str) -> int:
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        if name.startswith(("cls_token", "pos_embed", "patch_embed")):
            return 0
        return n + 1  # norme finale

    groups: dict = {}
    for name, p in model.backbone.named_parameters():
        lid = layer_id(name)
        if n_freeze_blocks > 0 and lid <= n_freeze_blocks:
            p.requires_grad = False
            continue
        wd = 0.0 if p.ndim <= 1 or name.endswith(".bias") else weight_decay
        g = groups.setdefault((lid, wd), {"params": [], "lr": lr * layer_decay ** (n + 1 - lid), "weight_decay": wd})
        g["params"].append(p)
    for name, p in model.head.named_parameters():
        wd = 0.0 if p.ndim <= 1 else weight_decay
        g = groups.setdefault(("head", wd), {"params": [], "lr": head_lr, "weight_decay": wd})
        g["params"].append(p)
    return list(groups.values())
