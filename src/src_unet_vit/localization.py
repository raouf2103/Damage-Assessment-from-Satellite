"""Module optionnel : localisation des bâtiments (U-Net) puis carte de dégâts.

Nécessite les images xBD ORIGINALES (1024x1024) et leurs fichiers JSON de polygones, pas le cache de vignettes :
    <racine>/images/<id>_pre_disaster.png , <id>_post_disaster.png
    <racine>/labels/<id>_pre_disaster.json, <id>_post_disaster.json
Dépendances : shapely, opencv ; entraînement : segmentation-models-pytorch (pip install segmentation-models-pytorch).
"""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np

from .geometry import crop_building
from .utils import CLASS_NAMES

DAMAGE_TO_ID = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3}
DAMAGE_COLORS = np.array([[46, 204, 113], [241, 196, 15], [230, 126, 34], [231, 76, 60]], dtype=np.uint8)  # RGB


def parse_label(json_path: str) -> list[dict]:
    """Liste de {wkt, subtype} pour un fichier label xBD (subtype absent pour les images « avant »)."""
    with open(json_path) as f:
        data = json.load(f)
    return [{"wkt": ft["wkt"], "subtype": ft.get("properties", {}).get("subtype")} for ft in data["features"]["xy"]]


def _rings(wkt_str: str) -> list[np.ndarray]:
    from shapely import wkt

    geom = wkt.loads(wkt_str)
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    return [np.round(np.array(p.exterior.coords)).astype(np.int32) for p in polys if not p.is_empty]


def rasterize_buildings(features: list[dict], size: int = 1024) -> np.ndarray:
    """Masque binaire (uint8 0/1) des bâtiments."""
    mask = np.zeros((size, size), np.uint8)
    for ft in features:
        for ring in _rings(ft["wkt"]):
            cv2.fillPoly(mask, [ring], 1)
    return mask


def rasterize_damage(features: list[dict], size: int = 1024) -> np.ndarray:
    """Masque de dégâts : 0 fond, 1..4 = no/minor/major/destroyed (labels « un-classified » ignorés)."""
    mask = np.zeros((size, size), np.uint8)
    for ft in features:
        cls = DAMAGE_TO_ID.get(ft.get("subtype"))
        if cls is None:
            continue
        for ring in _rings(ft["wkt"]):
            cv2.fillPoly(mask, [ring], cls + 1)
    return mask


def list_pairs(root: str) -> list[dict]:
    """Retrouve les paires (pre, post, label_pre, label_post) d'un dossier xBD."""
    pairs = []
    for pre in sorted(glob.glob(os.path.join(root, "images", "*_pre_disaster.png"))):
        base = os.path.basename(pre).replace("_pre_disaster.png", "")
        post = os.path.join(root, "images", f"{base}_post_disaster.png")
        lpre = os.path.join(root, "labels", f"{base}_pre_disaster.json")
        lpost = os.path.join(root, "labels", f"{base}_post_disaster.json")
        if all(os.path.exists(p) for p in (post, lpre, lpost)):
            pairs.append({"id": base, "pre": pre, "post": post, "label_pre": lpre, "label_post": lpost})
    return pairs


def iou_dice(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> tuple[float, float]:
    pred, target = pred.astype(bool), target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return float((inter + eps) / (union + eps)), float((2 * inter + eps) / (pred.sum() + target.sum() + eps))


def connected_boxes(mask: np.ndarray, min_area: int = 40) -> list[tuple[int, int, int, int]]:
    """Boîtes (x, y, w, h) des composantes connexes d'un masque binaire."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def _square_crop(img: np.ndarray, box, pad: float = 0.25) -> np.ndarray:
    x, y, w, h = box
    s = int(max(w, h) * (1 + 2 * pad))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(0, cx - s // 2), max(0, cy - s // 2)
    return img[y0 : y0 + s, x0 : x0 + s]


def damage_map(pre_rgb: np.ndarray, post_rgb: np.ndarray, building_mask: np.ndarray, classify_fn, size: int = 64,
               pad: float = 0.25, min_area: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Pipeline localisation -> classification.

    classify_fn(list_pre_crops, list_post_crops) -> tableau de classes (0..3), crops RGB uint8 redimensionnés à `size`.
    Retourne (image post colorée par niveau de dégât, classes prédites par bâtiment).
    """
    boxes = connected_boxes(building_mask, min_area)
    if not boxes:
        return post_rgb.copy(), np.array([], dtype=int)
    pres = [cv2.resize(_square_crop(pre_rgb, b, pad), (size, size)) for b in boxes]
    posts = [cv2.resize(_square_crop(post_rgb, b, pad), (size, size)) for b in boxes]
    classes = np.asarray(classify_fn(pres, posts)).astype(int)
    _, labels = cv2.connectedComponents(building_mask.astype(np.uint8), connectivity=8)
    out = post_rgb.copy()
    for (x, y, w, h), c in zip(boxes, classes):
        region = labels[y : y + h, x : x + w]
        comp = np.bincount(region[region > 0]).argmax() if (region > 0).any() else None
        if comp is not None:
            sel = labels == comp
            out[sel] = (0.45 * out[sel] + 0.55 * DAMAGE_COLORS[c]).astype(np.uint8)
    return out, classes


def predict_class_map(pre_rgb: np.ndarray, post_rgb: np.ndarray, building_mask: np.ndarray, classify_fn, size: int = 128,
                      pad: float = 0.5, min_area: int = 40, batch: int = 256) -> np.ndarray:
    """Carte de classes par pixel : 0 fond, 1..4 = no/minor/major/destroyed (même cadrage que l'entraînement)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(building_mask.astype(np.uint8), connectivity=8)
    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    out = np.zeros(building_mask.shape, np.uint8)
    for s in range(0, len(comps), batch):
        part = comps[s : s + batch]
        boxes = [(stats[i, 0], stats[i, 1], stats[i, 0] + stats[i, 2], stats[i, 1] + stats[i, 3]) for i in part]
        pres = [crop_building(pre_rgb, b, size, pad) for b in boxes]
        posts = [crop_building(post_rgb, b, size, pad) for b in boxes]
        classes = np.asarray(classify_fn(pres, posts)).astype(int)
        for i, c in zip(part, classes):
            x, y, w, h = (int(v) for v in stats[i, :4])
            region = labels[y : y + h, x : x + w] == i
            out[y : y + h, x : x + w][region] = c + 1
    return out


class PixelScorer:
    """Scores par pixel cumulés sur un jeu d'images : F1 de localisation, F1 par classe et leur moyenne harmonique.

    Le « score » = 0,3 * F1_loc + 0,7 * F1_dégâts imite la forme du score xView2 mais N'EST PAS le scorer officiel
    (les détails de calcul diffèrent) : ne pas le comparer au classement.
    """

    def __init__(self):
        self.loc = np.zeros(3, np.int64)
        self.cls = np.zeros((4, 3), np.int64)

    @staticmethod
    def _counts(a: np.ndarray, b: np.ndarray):
        tp = int((a & b).sum())
        return tp, int(a.sum()) - tp, int(b.sum()) - tp

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        self.loc += self._counts(pred > 0, gt > 0)
        for c in range(4):
            self.cls[c] += self._counts(pred == c + 1, gt == c + 1)

    @staticmethod
    def _f1(t) -> float:
        tp, fp, fn = (int(v) for v in t)
        d = 2 * tp + fp + fn
        return float("nan") if d == 0 else 2 * tp / d

    def result(self) -> dict:
        f1_loc, per = self._f1(self.loc), [self._f1(t) for t in self.cls]
        vals = [v for v in per if not np.isnan(v)]
        f1_dmg = len(vals) / sum(1.0 / max(v, 1e-9) for v in vals) if vals else float("nan")
        return {"f1_loc": f1_loc, "f1_dmg": f1_dmg, "score": 0.3 * f1_loc + 0.7 * f1_dmg, "per_class": dict(zip(CLASS_NAMES, per))}


# ------------------------------------------------------------------ entraînement U-Net (optionnel, nécessite torch + smp)
def load_image_rgb(path: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def build_unet(encoder: str = "resnet34", encoder_weights: str | None = "imagenet"):
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights, in_channels=3, classes=1)


def train_unet(train_pairs: list[dict], val_pairs: list[dict], device, epochs: int = 8, steps_per_epoch: int = 150,
               tile: int = 256, batch_size: int = 16, lr: float = 3e-4, max_images: int = 300, seed: int = 42, log=print):
    """U-Net binaire (bâtiment / fond), perte BCE + Dice, tuiles aléatoires. Retourne (modèle, historique)."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)

    def cache(pairs):
        sel = [pairs[i] for i in rng.permutation(len(pairs))[:max_images]]
        return [(load_image_rgb(p["pre"]), rasterize_buildings(parse_label(p["label_pre"]))) for p in sel]

    tr, va = cache(train_pairs), cache(val_pairs)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def sample(data, n):
        xs, ms = [], []
        for _ in range(n):
            img, m = data[rng.integers(len(data))]
            y0, x0 = rng.integers(0, img.shape[0] - tile + 1), rng.integers(0, img.shape[1] - tile + 1)
            xi, mi = img[y0 : y0 + tile, x0 : x0 + tile], m[y0 : y0 + tile, x0 : x0 + tile]
            if rng.random() < 0.5:
                xi, mi = xi[:, ::-1], mi[:, ::-1]
            xs.append(np.ascontiguousarray(xi)); ms.append(np.ascontiguousarray(mi))
        x = torch.from_numpy(np.stack(xs)).to(device).permute(0, 3, 1, 2).float() / 255
        return (x - mean) / std, torch.from_numpy(np.stack(ms)).to(device).float().unsqueeze(1)

    def loss_fn(logits, m):
        p = logits.sigmoid()
        dice = 1 - (2 * (p * m).sum() + 1) / (p.sum() + m.sum() + 1)
        return F.binary_cross_entropy_with_logits(logits, m) + dice

    model = build_unet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    for ep in range(epochs):
        model.train(); run = 0.0
        for _ in range(steps_per_epoch):
            x, m = sample(tr, batch_size)
            loss = loss_fn(model(x), m)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); run += loss.item()
        model.eval(); ious, dices = [], []
        with torch.no_grad():
            for _ in range(20):
                x, m = sample(va, batch_size)
                pred = (model(x).sigmoid() > 0.5).cpu().numpy()
                i, d = iou_dice(pred, m.cpu().numpy()); ious.append(i); dices.append(d)
        history.append({"epoch": ep + 1, "loss": run / steps_per_epoch, "val_iou": float(np.mean(ious)), "val_dice": float(np.mean(dices))})
        log(f"[U-Net] epoch {ep+1}/{epochs} loss={run/steps_per_epoch:.4f} IoU={np.mean(ious):.3f} Dice={np.mean(dices):.3f}")
    return model, history
