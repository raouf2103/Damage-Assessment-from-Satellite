"""Lecture xBD : paires d'images, étiquettes JSON, polygones WKT (sans dépendance à shapely)."""
from __future__ import annotations

import glob
import json
import os
import re

import cv2
import numpy as np

from .config import CLASS_ID, OFFICIAL

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_RING = re.compile(r"\(([^()]+)\)")


def parse_wkt(wkt: str) -> list[np.ndarray]:
    """Anneaux (N x 2) d'un POLYGON / MULTIPOLYGON WKT. Tous les anneaux sont traités comme des contours pleins
    (les trous sont ignorés : très rares sur les bâtiments xBD)."""
    rings = []
    for g in _RING.findall(wkt):
        v = np.array(_NUM.findall(g), dtype=np.float64)
        if v.size >= 6:
            rings.append(v[: (v.size // 2) * 2].reshape(-1, 2))
    return rings


def ring_area(r: np.ndarray) -> float:
    x, y = r[:, 0], r[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def rings_bounds(rings):
    a = np.concatenate(rings, 0)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def find_parts(root: str) -> list[tuple[str, str]]:
    """[(nom, chemin)] des dossiers contenant images/ et labels/ (racine ou un niveau en dessous)."""
    def ok(p):
        return os.path.isdir(os.path.join(p, "images")) and os.path.isdir(os.path.join(p, "labels"))
    parts = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        if ok(p):
            parts.append((d, p))
        else:
            for d2 in sorted(os.listdir(p)):
                p2 = os.path.join(p, d2)
                if os.path.isdir(p2) and ok(p2):
                    parts.append((d2, p2))
    if not parts:
        raise FileNotFoundError(f"Aucun dossier images/ + labels/ dans {root}")
    return parts


def disaster_of(pair_id: str) -> str:
    return re.sub(r"_\d+$", "", pair_id)


def list_pairs(root: str, max_pairs: int | None = None, seed: int = 0) -> list[dict]:
    """Toutes les paires (pre, post, labels) du jeu xBD, avec split officiel (train/test/hold)."""
    pairs = []
    for name, path in find_parts(root):
        for pre in sorted(glob.glob(os.path.join(path, "images", "*_pre_disaster.png"))):
            base = os.path.basename(pre).replace("_pre_disaster.png", "")
            d = {"part": name, "split_official": OFFICIAL.get(name.lower(), name.lower()), "id": base,
                 "disaster": disaster_of(base), "pre": pre,
                 "post": os.path.join(path, "images", f"{base}_post_disaster.png"),
                 "label_pre": os.path.join(path, "labels", f"{base}_pre_disaster.json"),
                 "label_post": os.path.join(path, "labels", f"{base}_post_disaster.json")}
            if all(os.path.exists(d[k]) for k in ("post", "label_pre", "label_post")):
                pairs.append(d)
    if max_pairs and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), max_pairs, replace=False))]
    return pairs


def read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def damage_id(subtype) -> int:
    """no-damage/minor/major/destroyed -> 0..3 ; autre (un-classified, absent) -> -1."""
    return CLASS_ID.get(subtype, -1)
