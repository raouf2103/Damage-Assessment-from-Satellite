"""Chargement du cache de vignettes xBD, split train/validation, contrôle des fuites."""
from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from .utils import N_CLASSES

META_CANDIDATES = ("disaster", "event", "img_id", "image_id", "tile", "group")
GROUP_CANDIDATES = ("img_id", "image_id", "tile", "group", "event", "disaster")


@dataclass
class Crops:
    """Vignettes avant/après d'un même bâtiment (uint8, N x H x W x 3) + étiquettes."""

    pre: np.ndarray
    post: np.ndarray
    y: np.ndarray
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def take(self, idx) -> "Crops":
        """Sous-ensemble (copie) selon un tableau d'indices."""
        return Crops(self.pre[idx], self.post[idx], self.y[idx], {k: v[idx] for k, v in self.meta.items()})


def load_crops(shard_dir: str, verbose: bool = True) -> Crops:
    """Charge tous les .npz d'un dossier en pré-allouant les tableaux (pas de doublement mémoire)."""
    shards = sorted(glob.glob(os.path.join(shard_dir, "*.npz")))
    if not shards:
        raise FileNotFoundError(f"Aucun .npz dans {shard_dir}")
    sizes, keys, shape = [], None, None
    for s in shards:
        with np.load(s, allow_pickle=True) as d:
            keys = set(d.files) if keys is None else keys & set(d.files)
            sizes.append(len(d["y"]))
            if shape is None:
                shape = d["pre"].shape[1:]
    n = int(sum(sizes))
    meta_keys = [k for k in META_CANDIDATES if k in keys]
    pre = np.empty((n, *shape), dtype=np.uint8)
    post = np.empty((n, *shape), dtype=np.uint8)
    y = np.empty(n, dtype=np.int64)
    meta = {k: [] for k in meta_keys}
    i = 0
    for s in shards:
        with np.load(s, allow_pickle=True) as d:
            m = len(d["y"])
            for dst, key in ((pre, "pre"), (post, "post")):
                a = d[key]
                if a.dtype != np.uint8:
                    a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
                if a.shape[1:] != shape:
                    raise ValueError(f"Forme incohérente dans {s}: {a.shape[1:]} != {shape}")
                dst[i : i + m] = a
            y[i : i + m] = d["y"]
            for k in meta_keys:
                meta[k].extend(list(d[k]))
            i += m
    if not set(np.unique(y)) <= set(range(N_CLASSES)):
        raise ValueError("Étiquettes hors de {0..3}")
    meta = {k: np.array(v) for k, v in meta.items()}
    if verbose:
        gb = (pre.nbytes + post.nbytes) / 1e9
        print(f"{shard_dir}: {n:,} paires, vignette {shape}, {gb:.2f} Go")
    return Crops(pre, post, y, meta)


def find_group_key(meta: dict) -> str | None:
    """Première clé de métadonnées utilisable pour un split par groupe (image / événement)."""
    return next((k for k in GROUP_CANDIDATES if k in meta), None)


def make_validation_split(y: np.ndarray, groups: np.ndarray | None = None, val_fraction: float = 0.15, seed: int = 42):
    """Split fit/validation. Par groupe si disponible, sinon stratifié (même appel que le notebook 1 -> mêmes indices)."""
    if groups is not None:
        sp = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        return next(sp.split(np.zeros(len(y)), y, groups=groups))
    sp = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    return next(sp.split(np.zeros(len(y)), y))


def fingerprints(c: Crops) -> np.ndarray:
    return np.array([hashlib.md5(p.tobytes() + q.tobytes()).hexdigest() for p, q in zip(c.pre, c.post)])


def count_overlap(a: Crops, b: Crops) -> int:
    """Nombre de paires strictement identiques entre deux jeux (détection de fuite)."""
    return len(set(fingerprints(a)) & set(fingerprints(b)))


def to_rgb(img: np.ndarray, stored_bgr: bool = True) -> np.ndarray:
    return img[..., ::-1] if stored_bgr else img
