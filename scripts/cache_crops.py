"""Cache before/after crops (128 px window) for a chosen set of buildings.

Sets:
  train_bal  official train split, classes balanced (equal sizes, spread over events)
  test       official test split, natural distribution
  hold       official hold split, natural distribution
  loeo       usable buildings of Matthew/Harvey/Michael (Protocol B); no-damage capped per event

--limit  train_bal: buildings per class | test, hold: total buildings (stratified, natural distribution)
         | loeo: not used (use --nd-cap)

Examples (from the repo root):
  python scripts/cache_crops.py --set train_bal --out cache
  python scripts/cache_crops.py --set test --limit 15000 --out cache
  python scripts/cache_crops.py --set loeo --nd-cap 5000 --out cache

Output: cache/<set>/shard_XXXX.npz (pre, post: uint8 (N,128,128,3); y: int labels) and cache/<set>/meta.csv
        (one row per crop: shard, idx, event, image, uid, split, subtype, y, side, black_pre, black_post).
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import INDEX_CSV, SEED, CLASS_TO_ID, LOEO_EVENTS
from src.splits import usable, protocol_a, balance
from src.crops import window_box, black_fraction


def stratified_limit(df, n, seed):
    """Random subset of n rows that keeps the natural class proportions."""
    if n is None or n >= len(df):
        return df
    frac = n / len(df)
    return pd.concat([g.sample(frac=frac, random_state=seed) for _, g in df.groupby("subtype")])


def select(df, name, limit, nd_cap, seed):
    if name == "train_bal":
        return balance(protocol_a(df)["train"], seed=seed, n_per_class=limit)
    if name in ("test", "hold"):
        return stratified_limit(protocol_a(df)[name], limit, seed)
    u = usable(df)
    u = u[u.event.isin(LOEO_EVENTS)]
    nd = u[u.subtype == "no-damage"]
    keep = pd.concat([g.sample(min(len(g), nd_cap), random_state=seed) for _, g in nd.groupby("event")])
    return pd.concat([u[u.subtype != "no-damage"], keep])


def cache(sel, out_dir, shard_size):
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = sel.sort_values(["pre_path", "post_path"]).reset_index(drop=True)
    pre_buf, post_buf, y_buf, meta, state = [], [], [], [], {"shard": 0}

    def flush():
        if not y_buf:
            return
        np.savez_compressed(out_dir / f"shard_{state['shard']:04d}.npz", pre=np.stack(pre_buf),
                            post=np.stack(post_buf), y=np.array(y_buf, dtype=np.int64))
        state["shard"] += 1
        pre_buf.clear(); post_buf.clear(); y_buf.clear()

    groups = sel.groupby(["pre_path", "post_path"], sort=False)
    for (pp, qp), g in tqdm(groups, total=groups.ngroups, desc="image pairs"):
        pre, post = Image.open(pp).convert("RGB"), Image.open(qp).convert("RGB")   # each image opened once
        for r in g.itertuples():
            box = window_box(r.x0, r.y0, r.x1, r.y1)
            a, b = pre.crop(box), post.crop(box)
            meta.append(dict(shard=state["shard"], idx=len(y_buf), event=r.event, image=r.image, uid=r.uid,
                             split=r.split, subtype=r.subtype, y=CLASS_TO_ID[r.subtype], side=round(r.side, 1),
                             black_pre=round(black_fraction(a), 4), black_post=round(black_fraction(b), 4)))
            pre_buf.append(np.asarray(a)); post_buf.append(np.asarray(b)); y_buf.append(CLASS_TO_ID[r.subtype])
            if len(y_buf) >= shard_size:
                flush()
    flush()
    m = pd.DataFrame(meta)
    m.to_csv(out_dir / "meta.csv", index=False)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["train_bal", "test", "hold", "loeo"])
    ap.add_argument("--index", default=str(INDEX_CSV))
    ap.add_argument("--out", default="cache")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--nd-cap", type=int, default=5000, help="loeo: max no-damage buildings per event")
    ap.add_argument("--shard-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = pd.read_csv(a.index)
    sel = select(df, a.set, a.limit, a.nd_cap, a.seed)
    print(f"{a.set}: {len(sel)} crops to cache")
    m = cache(sel, Path(a.out) / a.set, a.shard_size)
    print(m.subtype.value_counts().to_string())
    print("share with >5% black pixels (pre or post):",
          round(((m.black_pre > 0.05) | (m.black_post > 0.05)).mean(), 4))
    print(f"saved {m.shard.nunique()} shard(s) + meta.csv in {Path(a.out) / a.set}")