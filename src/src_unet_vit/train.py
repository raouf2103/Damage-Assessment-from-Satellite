"""Fine-tuning du modèle siamois : augmentations appariées, AMP, LLRD, cosine+warmup, EMA, arrêt précoce sur la validation."""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .losses import OrdinalCELoss
from .models import build_siamese, layerwise_param_groups
from .utils import N_CLASSES, set_seed

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@dataclass
class FinetuneConfig:
    seed: int = 42
    img_size: int = 224
    batch_size: int = 64
    epochs: int = 6
    lr: float = 5e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.05
    layer_decay: float = 0.75
    n_freeze_blocks: int = 4
    warmup_frac: float = 0.1
    lam_ordinal: float = 1.0
    label_smoothing: float = 0.05
    photometric: float = 0.1
    amp: bool = True
    patience: int = 3
    grad_clip: float = 1.0
    bgr: bool = True
    arch: str = "vits16"        # "vits16" ou "vitb16"
    tag: str = ""               # étiquette de configuration (nom de fichier des checkpoints)
    ema_decay: float = 0.0      # 0 = désactivé ; sinon moyenne mobile exponentielle des poids (ex. 0.999)


def ckpt_name(cfg: FinetuneConfig) -> str:
    """Nom du checkpoint. Conserve l'ancien nom pour la config par défaut (compatibilité notebook 02 / démo)."""
    if cfg.arch == "vits16" and not cfg.tag:
        return f"siamese_vit_seed{cfg.seed}.pth"
    return "_".join(["siamese", cfg.arch] + ([cfg.tag] if cfg.tag else []) + [f"seed{cfg.seed}"]) + ".pth"


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def to_tensor(batch_u8: np.ndarray, device: torch.device, bgr: bool) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device).permute(0, 3, 1, 2).float() / 255.0
    return x.flip(1) if bgr else x


def _dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(2, 3))


def random_dihedral_pair(a: torch.Tensor, b: torch.Tensor, gen: torch.Generator):
    """Même transformation (8 symétries du carré) appliquée à l'avant ET à l'après de chaque exemple."""
    ks = torch.randint(0, 8, (a.shape[0],), generator=gen).to(a.device)
    a2, b2 = a.clone(), b.clone()
    for k in range(8):
        idx = (ks == k).nonzero(as_tuple=True)[0]
        if len(idx):
            a2[idx], b2[idx] = _dihedral(a[idx], k), _dihedral(b[idx], k)
    return a2, b2


def _photometric(x: torch.Tensor, amount: float, gen: torch.Generator) -> torch.Tensor:
    """Jitter luminosité/contraste INDÉPENDANT par image : simule des conditions de prise de vue différentes."""
    n = x.shape[0]
    gain = 1 + (torch.rand(n, 1, 1, 1, generator=gen) * 2 - 1) * amount
    bias = (torch.rand(n, 1, 1, 1, generator=gen) * 2 - 1) * amount / 2
    return (x * gain.to(x.device) + bias.to(x.device)).clamp(0, 1)


def prepare_pair(pre_u8, post_u8, cfg: FinetuneConfig, device, augment: bool = False, gen=None):
    a, b = to_tensor(pre_u8, device, cfg.bgr), to_tensor(post_u8, device, cfg.bgr)
    s = (cfg.img_size, cfg.img_size)
    a = F.interpolate(a, size=s, mode="bilinear", align_corners=False)
    b = F.interpolate(b, size=s, mode="bilinear", align_corners=False)
    if augment:
        a, b = random_dihedral_pair(a, b, gen)
        if cfg.photometric > 0:
            a, b = _photometric(a, cfg.photometric, gen), _photometric(b, cfg.photometric, gen)
    mean = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)
    return (a - mean) / std, (b - mean) / std


def _tta_views(a: torch.Tensor, b: torch.Tensor, mode: int):
    if mode == 8:      # les 8 symétries du carré, identiques sur l'avant et l'après
        return [(_dihedral(a, k), _dihedral(b, k)) for k in range(8)]
    if mode == 3:      # identité, flip horizontal, flip vertical
        return [(a, b), (a.flip(-1), b.flip(-1)), (a.flip(-2), b.flip(-2))]
    return [(a, b)]


@torch.no_grad()
def predict_logits(model, pre, post, idx, cfg: FinetuneConfig, device, tta=False, batch_size: int | None = None):
    """Logits (N x 4). tta : False/0 = aucun ; True/3 = 3 vues (flips) ; 8 = 8 symétries."""
    mode = 3 if tta is True else int(tta)
    if mode not in (0, 3, 8):
        raise ValueError("tta doit valoir False, True, 3 ou 8")
    model.eval()
    bs, out = batch_size or cfg.batch_size * 2, []
    for i in range(0, len(idx), bs):
        j = idx[i : i + bs]
        a, b = prepare_pair(pre[j], post[j], cfg, device, augment=False)
        with _autocast(device, cfg.amp):
            views = _tta_views(a, b, mode)
            lg = sum(model(x, y).float() for x, y in views) / len(views)
        out.append(lg.cpu().numpy())
    return np.concatenate(out)


def train_siamese(pre, post, y, idx_fit, idx_val, cfg: FinetuneConfig, device, out_dir: str, class_weights=None, log=print):
    """Entraîne un siamois ; renvoie (modèle au meilleur epoch de validation, historique, chemin du .pth)."""
    set_seed(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    model = build_siamese(pretrained=True, n_classes=N_CLASSES, arch=cfg.arch).to(device)
    groups = layerwise_param_groups(model, cfg.lr, cfg.head_lr, cfg.weight_decay, cfg.layer_decay, cfg.n_freeze_blocks)
    opt = torch.optim.AdamW(groups)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    steps_per_epoch = math.ceil(len(idx_fit) / cfg.batch_size)
    total, warm = steps_per_epoch * cfg.epochs, max(1, int(cfg.warmup_frac * steps_per_epoch * cfg.epochs))

    def lr_mult(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    ema = None
    if cfg.ema_decay > 0:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    eval_model = ema if ema is not None else model

    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = OrdinalCELoss(N_CLASSES, cfg.lam_ordinal, cfg.label_smoothing, class_weights).to(device)
    gen, rng = torch.Generator().manual_seed(cfg.seed), np.random.default_rng(cfg.seed)
    ckpt = os.path.join(out_dir, ckpt_name(cfg))
    best, bad, step, history = -1.0, 0, 0, []
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{cfg.arch}/{cfg.tag or 'défaut'}/seed {cfg.seed}] {n_train/1e6:.1f} M paramètres entraînés | {steps_per_epoch} pas/epoch | EMA={cfg.ema_decay}")

    for epoch in range(cfg.epochs):
        model.train()
        perm, t0, run = rng.permutation(idx_fit), time.time(), 0.0
        for s in range(steps_per_epoch):
            j = np.sort(perm[s * cfg.batch_size : (s + 1) * cfg.batch_size])
            a, b = prepare_pair(pre[j], post[j], cfg, device, augment=True, gen=gen)
            t = torch.from_numpy(y[j]).to(device)
            m = lr_mult(step)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * m
            with _autocast(device, cfg.amp):
                logits = model(a, b)
            loss = criterion(logits.float(), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                d = min(cfg.ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d).add_(p.detach(), alpha=1 - d)
            step += 1
            run += loss.item()
        val_logits = predict_logits(eval_model, pre, post, idx_val, cfg, device)
        f1 = f1_score(y[idx_val], val_logits.argmax(1), average="macro")
        history.append({"epoch": epoch + 1, "train_loss": run / steps_per_epoch, "val_macro_f1": float(f1), "seconds": time.time() - t0})
        log(f"[{cfg.arch}/{cfg.tag or 'défaut'}/seed {cfg.seed}] epoch {epoch+1}/{cfg.epochs} loss={run/steps_per_epoch:.4f} val macro-F1={f1:.4f} ({time.time()-t0:.0f}s)")
        if f1 > best:
            best, bad = f1, 0
            torch.save(eval_model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                log("  arrêt précoce")
                break
    eval_model.load_state_dict(torch.load(ckpt, map_location=device))
    return eval_model, history, ckpt
