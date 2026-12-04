"""Catalogues : une table par paire d'images (métadonnées, effectifs) et une table par bâtiment (étiquette, géométrie)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import N_CLASSES
from .io import damage_id, parse_wkt, read_json, ring_area, rings_bounds

META_KEYS = ["gsd", "off_nadir_angle", "sun_elevation", "sun_azimuth", "target_azimuth", "disaster_type", "sensor"]


def _one_pair(p: dict):
    post = read_json(p["label_post"])
    pre = read_json(p["label_pre"])
    mp, mq = post.get("metadata", {}), pre.get("metadata", {})
    W = float(mp.get("width", 1024)); H = float(mp.get("height", 1024))
    rows, counts, n_uncl = [], [0] * N_CLASSES, 0
    for fi, ft in enumerate(post.get("features", {}).get("xy", [])):
        cls = damage_id(ft.get("properties", {}).get("subtype"))
        rings = parse_wkt(ft.get("wkt", ""))
        if not rings:
            continue
        x0, y0, x1, y1 = rings_bounds(rings)
        if cls < 0:
            n_uncl += 1
        else:
            counts[cls] += 1
        rows.append((p["part"], p["id"], p["disaster"], fi, cls, sum(ring_area(r) for r in rings), x1 - x0, y1 - y0,
                     x0, y0, x1, y1, int(x0 <= 1 or y0 <= 1 or x1 >= W - 1 or y1 >= H - 1)))
    row = {"part": p["part"], "pair_id": p["id"], "disaster": p["disaster"], "split_official": p["split_official"],
           "n_buildings": sum(counts), "n_unclassified": n_uncl, **{f"n_c{k}": counts[k] for k in range(N_CLASSES)}}
    for k in META_KEYS:
        row[f"{k}_post"] = mp.get(k, np.nan)
    row["off_nadir_pre"] = mq.get("off_nadir_angle", np.nan)
    row["sun_elevation_pre"] = mq.get("sun_elevation", np.nan)
    row["date_pre"] = mq.get("capture_date"); row["date_post"] = mp.get("capture_date")
    return row, rows


BUILD_COLS = ["part", "pair_id", "disaster", "fi", "cls", "area", "w", "h", "x0", "y0", "x1", "y1", "border"]


def build_catalogs(pairs: list[dict], n_jobs: int = -1):
    """Retourne (pair_df, building_df). Les étiquettes viennent du JSON *post* (sous-type de dégât)."""
    res = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_one_pair)(p) for p in pairs)
    pdf = pd.DataFrame([r for r, _ in res])
    bdf = pd.DataFrame([x for _, rows in res for x in rows], columns=BUILD_COLS)
    for c in ("date_pre", "date_post"):
        pdf[c] = pd.to_datetime(pdf[c], errors="coerce", utc=True)
    pdf["gap_days"] = (pdf["date_post"] - pdf["date_pre"]).dt.days
    bdf["cls"] = bdf["cls"].astype(np.int64)
    return pdf, bdf
