"""Extraction des vignettes avant/après (+ masque du bâtiment) et écriture du dataset préparé sur disque."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .io import parse_wkt, read_json, read_rgb


def _crop_one(pre, post, rings, box, size, pad, min_side):
    """Vignette carrée centrée sur le bâtiment, avec contexte. Retourne (pre, post, masque, chg, mask_frac)."""
    x0, y0, x1, y1 = box
    H, W = pre.shape[:2]
    side = max(float(min_side), max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad))
    side = int(min(round(side), min(H, W)))
    c = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    a = cv2.resize(cv2.getRectSubPix(pre, (side, side), c), (size, size), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.getRectSubPix(post, (side, side), c), (size, size), interpolation=cv2.INTER_AREA)
    m = np.zeros((size, size), np.uint8)
    for r in rings:                                             # coordonnées image -> coordonnées de la vignette
        pts = (r - (np.array(c) - (side - 1) / 2.0) + 0.5) * size / side - 0.5
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, shift=4)
    inside = m > 0
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    chg = float(np.abs(gb - ga)[inside].mean() / 255.0) if inside.any() else 0.0
    return a, b, m, chg, float(inside.mean())


def _extract_pair(info: dict, rows: pd.DataFrame, size: int, pad: float, min_side: int):
    pre, post = read_rgb(info["pre"]), read_rgb(info["post"])
    feats = read_json(info["label_post"])["features"]["xy"]
    A = np.empty((len(rows), size, size, 3), np.uint8); B = np.empty_like(A)
    M = np.empty((len(rows), size, size), np.uint8); chg = np.zeros(len(rows), np.float32); mf = np.zeros(len(rows), np.float32)
    for k, r in enumerate(rows.itertuples(index=False)):
        rings = parse_wkt(feats[int(r.fi)]["wkt"])
        A[k], B[k], M[k], chg[k], mf[k] = _crop_one(pre, post, rings, (r.x0, r.y0, r.x1, r.y1), size, pad, min_side)
    return A, B, M, chg, mf


def build_prepared(sel: pd.DataFrame, pairs_by_id: dict, out_dir: str, size: int = 96, pad: float = 0.5,
                   min_side: int = 24, n_jobs: int = -1, chunk: int = 32) -> pd.DataFrame:
    """Écrit out_dir/{pre,post,mask}.npy (memmap) et retourne la table `sel` triée, avec colonnes row, chg, mask_frac.

    `sel` : une ligne par bâtiment retenu (colonnes part, pair_id, fi, x0..y1, cls, split, ...).
    pairs_by_id : {(part, pair_id): dict de chemins} (voir io.list_pairs).
    """
    os.makedirs(out_dir, exist_ok=True)
    sel = sel.sort_values(["part", "pair_id", "fi"]).reset_index(drop=True)
    n = len(sel)
    est = n * (2 * size * size * 3 + size * size) / 1e9
    print(f"{n:,} vignettes {size}x{size} (contexte x{1+2*pad:.1f}) -> ~{est:.1f} Go dans {out_dir}", flush=True)
    mk = lambda name, shape: np.lib.format.open_memmap(os.path.join(out_dir, name), mode="w+", dtype=np.uint8, shape=shape)
    PRE, POST, MASK = mk("pre.npy", (n, size, size, 3)), mk("post.npy", (n, size, size, 3)), mk("mask.npy", (n, size, size))
    chg, mf = np.zeros(n, np.float32), np.zeros(n, np.float32)
    groups = [(key, g) for key, g in sel.groupby(["part", "pair_id"], sort=True)]
    done = 0
    for i in range(0, len(groups), chunk):
        part = groups[i:i + chunk]
        res = Parallel(n_jobs=n_jobs)(delayed(_extract_pair)(pairs_by_id[key], g, size, pad, min_side) for key, g in part)
        for (key, g), (A, B, M, c, f) in zip(part, res):
            idx = g.index.to_numpy()                       # contigu : trié par (part, pair_id, fi)
            PRE[idx], POST[idx], MASK[idx], chg[idx], mf[idx] = A, B, M, c, f
        done += sum(len(g) for _, g in part)
        print(f"  {done:,}/{n:,} vignettes", end="\r", flush=True)
    for m in (PRE, POST, MASK):
        m.flush()
    sel["row"] = np.arange(n); sel["chg"] = chg; sel["mask_frac"] = mf
    print(f"\nterminé : {n:,} vignettes", flush=True)
    return sel


def save_prepared_meta(sel: pd.DataFrame, out_dir: str, info: dict):
    sel.to_csv(os.path.join(out_dir, "meta.csv"), index=False)
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
