"""Read the crop cache written by scripts/cache_crops.py."""
from pathlib import Path
import numpy as np
import pandas as pd

BLACK_THR = 0.05   # crops with more than 5% pure-black pixels (pre or post) are dropped


def load_meta(set_dir, index_csv, black_thr=BLACK_THR):
    """meta.csv + building boxes from the index. Row i of meta = crop i across shards, in order."""
    set_dir = Path(set_dir)
    meta = pd.read_csv(set_dir / "meta.csv")
    idx = pd.read_csv(index_csv, usecols=["image", "uid", "x0", "y0", "x1", "y1"])
    meta = meta.merge(idx, on=["image", "uid"], how="left", validate="one_to_one")
    assert meta.x0.notna().all(), "some cached crops are missing in the index"
    meta["keep"] = ~((meta.black_pre > black_thr) | (meta.black_post > black_thr))
    return meta


def iter_shards(set_dir, meta):
    """Yield (row positions in meta, pre, post) shard by shard."""
    for s in sorted(meta.shard.unique()):
        rows = np.flatnonzero((meta.shard == s).values)
        z = np.load(Path(set_dir) / f"shard_{s:04d}.npz")
        assert len(rows) == len(z["y"])
        yield rows, z["pre"], z["post"]
