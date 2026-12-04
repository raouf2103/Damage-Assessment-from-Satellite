"""Réseaux : classifieur siamois (ViT DINO, ViT-B ou ConvNeXt-T) pour un bâtiment (avant/après) et ViT + U-Net pour segmenter la scène.

Encodeurs disponibles (`arch`) :
* ``vits16`` / ``vitb16`` : ViT DINO auto-supervisé (Caron et al. 2021), via torch.hub ;
* ``convnext_tiny``       : ConvNeXt-T supervisé ImageNet (Liu et al. 2022), via torchvision -> famille convolutive, diversité pour l'ensemble ;
* ``tiny``                : mini ViT aléatoire pour tester le code sans télécharger de poids.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_CLASSES

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ARCHS = ("vits16", "vitb16", "convnext_tiny", "tiny")


class TinyViT(nn.Module):
    """ViT minuscule (aléatoire) avec la même interface que le ViT DINO : embed_dim, blocks, norm, get_intermediate_layers."""

    def __init__(self, dim=64, depth=4, heads=2, patch=16):
        super().__init__()
        self.embed_dim, self.patch = dim, patch
        self.proj = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 2, batch_first=True, norm_first=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def get_intermediate_layers(self, x, n=1):
        t = self.proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1)
        outs = []
        for i, b in enumerate(self.blocks):
            t = b(t)
            if len(self.blocks) - i <= n:
                outs.append(self.norm(t))
        return outs


class ConvNeXtEncoder(nn.Module):
    """ConvNeXt-T (torchvision) exposé comme un « ViT » : `embed_dim`, `blocks` (unités gelables), `norm`, `tokens(x)`.

    Les 8 modules de `features` (stem, stage1, descente, stage2, descente, stage3, descente, stage4) sont les « blocs » ;
    la grille de sortie est à 1/32 (7x7 pour 224 px) et sert au pooling masqué comme les patchs du ViT.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision
        w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.convnext_tiny(weights=w)
        self.features, self.norm = m.features, m.classifier[0]          # norm = LayerNorm2d final du modèle ImageNet
        self.embed_dim, self.patch = 768, 32

    @property
    def blocks(self):
        return self.features

    def tokens(self, x):
        f = self.norm(self.features(x))                                  # (B, 768, h, w)
        return f.mean((2, 3)), f.flatten(2).transpose(1, 2), tuple(f.shape[-2:])


def load_vit(arch: str = "vits16", pretrained: bool = True) -> nn.Module:
    """Charge l'encodeur demandé (voir ARCHS). Internet requis si pretrained=True (DINO via torch.hub, ConvNeXt via torchvision)."""
    if arch == "tiny":
        return TinyViT()
    if arch == "convnext_tiny":
        return ConvNeXtEncoder(pretrained)
    if arch in ("vits16", "vitb16"):
        return torch.hub.load("facebookresearch/dino:main", f"dino_{arch}", pretrained=pretrained)
    raise ValueError(f"Architecture inconnue : {arch} (choix : {ARCHS})")


def freeze_except_last(vit: nn.Module, k: int):
    for p in vit.parameters():
        p.requires_grad = False
    if k > 0:
        for blk in vit.blocks[-k:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in vit.norm.parameters():
            p.requires_grad = True


# --------------------------------------------------------------------------------------------------------------------
# 1) Classification d'un bâtiment : ViT siamois (poids partagés) + pooling masqué + tête sur [a, b, |b-a|, a*b]
# --------------------------------------------------------------------------------------------------------------------
class SiameseViT(nn.Module):
    """Classifieur siamois : encodeur partagé (ViT ou ConvNeXt) sur avant/après + pooling masqué + tête sur [a, b, |b-a|, a*b].

    Le nom `SiameseViT` est conservé pour la compatibilité ; `arch` choisit l'encodeur (voir ARCHS). L'encodeur est dans `self.vit`.
    """

    def __init__(self, arch="vits16", img_size=224, n_classes=N_CLASSES, unfreeze_last=4, drop=0.2, use_mask=True, pretrained=True):
        super().__init__()
        self.arch, self.vit = arch, load_vit(arch, pretrained)
        d = self.vit.embed_dim
        self.img_size, self.use_mask = img_size, use_mask
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1))
        freeze_except_last(self.vit, unfreeze_last)
        fdim = 2 * d                                            # [CLS ou moyenne globale, moyenne des positions dans le masque]
        self.head = nn.Sequential(nn.LayerNorm(4 * fdim), nn.Dropout(drop), nn.Linear(4 * fdim, 512), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(512, n_classes))

    def _tokens(self, x):
        """(global, positions (B,N,D), (gh, gw)) pour un ViT (patch 16) comme pour un ConvNeXt (1/32)."""
        if hasattr(self.vit, "tokens"):
            return self.vit.tokens(x)
        tok = self.vit.get_intermediate_layers(x, n=1)[0]       # (B, 1+N, D)
        return tok[:, 0], tok[:, 1:], (x.shape[-2] // 16, x.shape[-1] // 16)

    def encode(self, x, mask=None):
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        cls, pt, grid = self._tokens((x - self.mean) / self.std)
        if self.use_mask and mask is not None:
            w = F.adaptive_avg_pool2d(mask, grid).flatten(1) + 1e-3                      # (B, N) poids = part de la case dans le bâtiment
            mean = (pt * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True)
        else:
            mean = pt.mean(1)
        return torch.cat([cls, mean], 1)

    def forward(self, pre, post, mask=None):
        B = pre.shape[0]
        f = self.encode(torch.cat([pre, post], 0), None if mask is None else torch.cat([mask, mask], 0))
        a, b = f[:B], f[B:]
        return self.head(torch.cat([a, b, (b - a).abs(), a * b], 1))

    def param_groups(self, lr_head, lr_enc, wd, layer_decay=1.0):
        """Groupes d'optimisation. layer_decay < 1 : décroissance du taux d'apprentissage par couche (LLRD) -> les couches
        profondes apprennent plus vite que les premières ; 1.0 = un seul taux pour tout l'encodeur."""
        groups = [{"params": list(self.head.parameters()), "lr": lr_head, "weight_decay": wd}]
        units, seen = list(self.vit.blocks), set()
        for i, u in enumerate(units):
            ps = [p for p in u.parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": lr_enc * layer_decay ** (len(units) - 1 - i), "weight_decay": wd})
                seen |= {id(p) for p in ps}
        rest = [p for p in self.vit.parameters() if p.requires_grad and id(p) not in seen]
        if rest:
            groups.append({"params": rest, "lr": lr_enc, "weight_decay": wd})
        return groups


# --------------------------------------------------------------------------------------------------------------------
# 2) Segmentation de la scène : ViT siamois (changement multi-niveaux) + décodeur U-Net avec skips CNN haute résolution
# --------------------------------------------------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


def up2(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class ViTUNet(nn.Module):
    """Entrée : pre, post (B,3,H,W) dans [0,1], H et W multiples de 16. Sortie : logits (B, 5, H, W) : fond + 4 niveaux de dégât."""

    def __init__(self, arch="vits16", n_classes=5, taps=(3, 6, 9, 11), unfreeze_last=4):
        super().__init__()
        self.vit = load_vit(arch)
        d, depth = self.vit.embed_dim, len(self.vit.blocks)
        self.taps = tuple(t for t in taps if t < depth) or (depth - 1,)
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1))
        freeze_except_last(self.vit, unfreeze_last)
        self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(3 * d, 192, 1, bias=False), nn.BatchNorm2d(192), nn.ReLU(inplace=True)) for _ in self.taps])
        self.mix = ConvBlock(192 * len(self.taps), 256)
        self.e0, self.e1, self.e2, self.e3 = ConvBlock(6, 32), ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 192)
        self.d3, self.d2, self.d1, self.d0 = ConvBlock(256 + 192, 192), ConvBlock(192 + 128, 128), ConvBlock(128 + 64, 64), ConvBlock(64 + 32, 32)
        self.out = nn.Conv2d(32, n_classes, 1)

    def vit_maps(self, x):
        B, _, H, W = x.shape
        depth = len(self.vit.blocks)
        n = depth - min(self.taps)
        outs = self.vit.get_intermediate_layers((x - self.mean) / self.std, n=n)        # blocs [depth-n .. depth-1]
        first = depth - n
        gh, gw = H // 16, W // 16
        return [outs[t - first][:, 1:].transpose(1, 2).reshape(B, -1, gh, gw) for t in self.taps]

    def forward(self, pre, post):
        B = pre.shape[0]
        maps = self.vit_maps(torch.cat([pre, post], 0))
        v = []
        for m, fuse in zip(maps, self.fuse):
            a, b = m[:B], m[B:]
            v.append(fuse(torch.cat([a, b, (b - a).abs()], 1)))
        v = self.mix(torch.cat(v, 1))                                                    # 1/16
        x0 = torch.cat([pre, post], 1)
        e0 = self.e0(x0); e1 = self.e1(F.max_pool2d(e0, 2)); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        d3 = self.d3(torch.cat([up2(v, e3), e3], 1))
        d2 = self.d2(torch.cat([up2(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up2(d2, e1), e1], 1))
        d0 = self.d0(torch.cat([up2(d1, e0), e0], 1))
        return self.out(d0)

    def param_groups(self, lr_dec, lr_enc, wd):
        enc = [p for p in self.vit.parameters() if p.requires_grad]
        ids = {id(p) for p in enc}
        dec = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return [{"params": dec, "lr": lr_dec, "weight_decay": wd}, {"params": enc, "lr": lr_enc, "weight_decay": wd}]
