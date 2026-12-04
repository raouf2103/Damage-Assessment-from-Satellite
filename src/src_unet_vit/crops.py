"""Du jeu xBD complet (images 1024x1024 + polygones) à un jeu de vignettes avant/après avec identifiants d'image et de catastrophe."""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import Crops
from .geometry import crop_building
from .localization import DAMAGE_TO_ID, list_pairs
from .utils import N_CLASSES


def disaster_of(pair_id: str) -> str:
    """'hurricane-harvey_00000012' -> 'hurricane-harvey'."""
    return re.sub(r"_\d+$", "", pair_id)


def index_pairs(root: str, parts: dict, max_pairs_per_part: int | None = None) -> list[dict]:
    """Liste les paires de chaque sous-dossier. parts = {"train": ["tier1", "tier3"], "test": ["test"], ...}."""
    out = []
    for split, plist in parts.items():
        for part in plist:
            pairs = list_pairs(os.path.join(root, part))
            if max_pairs_per_part and len(pairs) > max_pairs_per_part:
                pairs = pairs[:: max(1, len(pairs) // max_pairs_per_part)][:max_pairs_per_part]
            out.extend({"split": split, "part": part, **p} for p in pairs)
    return out


def _labels_for_pair(split: str, part: str, pid: str, label_post: str) -> list[tuple]:
    from shapely import wkt

    with open(label_post) as f:
        feats = json.load(f)["features"]["xy"]
    rows = []
    for ft in feats:
        cls = DAMAGE_TO_ID.get(ft.get("properties", {}).get("subtype"))
        if cls is None:                       # « un-classified » ignoré
            continue
        geom = wkt.loads(ft["wkt"])
        if geom.is_empty:
            continue
        x0, y0, x1, y1 = geom.bounds
        rows.append((split, part, pid, disaster_of(pid), cls, x0, y0, x1, y1))
    return rows


def build_building_table(pairs: list[dict], n_jobs: int = -1):
    """Table (une ligne par bâtiment) : split, part, pair_id, disaster, cls, x0, y0, x1, y1 + index des chemins d'images."""
    res = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_labels_for_pair)(p["split"], p["part"], p["id"], p["label_post"]) for p in pairs)
    cols = ["split", "part", "pair_id", "disaster", "cls", "x0", "y0", "x1", "y1"]
    df = pd.DataFrame([r for rows in res for r in rows], columns=cols)
    df["cls"] = df["cls"].astype(np.int64)
    index = {(p["part"], p["id"]): {"pre": p["pre"], "post": p["post"]} for p in pairs}
    return df, index


def sample_per_class(df: pd.DataFrame, n_per_class: int, seed: int = 42, balance: bool = True) -> pd.DataFrame:
    """Échantillon par classe, ordre d'origine conservé (regroupe les paires).

    balance=True : même nombre de bâtiments pour chaque classe = min(n_per_class, effectif de la plus petite classe présente).
    balance=False : plafond n_per_class appliqué séparément à chaque classe (jeu non équilibré si une classe est rare).
    """
    rng = np.random.default_rng(seed)
    cls = df["cls"].to_numpy()
    counts = [int((cls == c).sum()) for c in range(N_CLASSES)]
    present = [c for c in counts if c > 0]
    n_eff = min(n_per_class, min(present)) if (balance and present) else n_per_class
    sel = [rng.choice(np.where(cls == c)[0], min(n_eff, counts[c]), replace=False) for c in range(N_CLASSES)]
    return df.iloc[np.sort(np.concatenate(sel))].reset_index(drop=True)


def sample_natural(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Échantillon aléatoire uniforme : conserve la distribution naturelle des classes."""
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(df), min(n, len(df)), replace=False))
    return df.iloc[sel].reset_index(drop=True)


def extract_crops(df: pd.DataFrame, pair_index: dict, prefix: str, size: int = 128, pad: float = 0.5, n_threads: int = 4) -> Crops:
    """Extrait les vignettes (RGB uint8) de chaque bâtiment de df vers <prefix>_pre.npy / _post.npy (memmap) + _meta.npz."""
    from tqdm.auto import tqdm

    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    n = len(df)
    pre_mm = np.lib.format.open_memmap(prefix + "_pre.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    post_mm = np.lib.format.open_memmap(prefix + "_post.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    boxes = df[["x0", "y0", "x1", "y1"]].to_numpy(dtype=np.float64)
    groups = df.groupby(["part", "pair_id"], sort=False).indices

    def load_rgb(path: str) -> np.ndarray:
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def work(item):
        (part, pid), rows = item
        paths = pair_index[(part, pid)]
        pre, post = load_rgb(paths["pre"]), load_rgb(paths["post"])
        a = np.stack([crop_building(pre, boxes[r], size, pad) for r in rows])
        b = np.stack([crop_building(post, boxes[r], size, pad) for r in rows])
        return rows, a, b

    with ThreadPoolExecutor(n_threads) as ex:
        for rows, a, b in tqdm(ex.map(work, groups.items()), total=len(groups), desc=os.path.basename(prefix)):
            pre_mm[rows], post_mm[rows] = a, b
    pre_mm.flush(); post_mm.flush(); del pre_mm, post_mm
    np.savez(prefix + "_meta.npz", y=df["cls"].to_numpy(np.int64), pair_id=df["pair_id"].to_numpy(str),
             disaster=df["disaster"].to_numpy(str), part=df["part"].to_numpy(str))
    return load_crop_arrays(prefix)


def load_crop_arrays(prefix: str) -> Crops:
    """Recharge des vignettes extraites (memmap en lecture : pas de copie en RAM)."""
    z = np.load(prefix + "_meta.npz")
    return Crops(np.load(prefix + "_pre.npy", mmap_mode="r"), np.load(prefix + "_post.npy", mmap_mode="r"), z["y"],
                 {"pair_id": z["pair_id"], "disaster": z["disaster"], "part": z["part"]})
