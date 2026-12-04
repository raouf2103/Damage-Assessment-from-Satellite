import numpy as np
import pytest

from xbd.data import count_overlap, find_group_key, load_crops, make_validation_split


def _write(path, n, seed, groups=False):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for s in range(2):
        m = n // 2
        kw = dict(pre=rng.integers(0, 255, (m, 8, 8, 3), dtype=np.uint8), post=rng.integers(0, 255, (m, 8, 8, 3), dtype=np.uint8), y=rng.integers(0, 4, m))
        if groups:
            kw["img_id"] = np.array([f"img{(s * m + i) // 5}" for i in range(m)])
        np.savez(path / f"shard_{s}.npz", **kw)


def test_load_crops_shapes_and_meta(tmp_path):
    _write(tmp_path / "a", 40, 0, groups=True)
    c = load_crops(str(tmp_path / "a"), verbose=False)
    assert len(c) == 40 and c.pre.shape == (40, 8, 8, 3) and c.pre.dtype == np.uint8
    assert find_group_key(c.meta) == "img_id"


def test_split_is_deterministic_and_disjoint():
    y = np.repeat(np.arange(4), 250)
    a1, v1 = make_validation_split(y, None, 0.15, 42)
    a2, v2 = make_validation_split(y, None, 0.15, 42)
    assert np.array_equal(a1, a2) and np.array_equal(v1, v2)
    assert not set(a1) & set(v1) and len(a1) + len(v1) == len(y)
    assert np.bincount(y[v1]).std() < 2        # stratifié


def test_group_split_never_shares_a_group():
    y = np.tile(np.arange(4), 100)
    g = np.repeat(np.arange(100), 4)
    fit, val = make_validation_split(y, g, 0.2, 0)
    assert not set(g[fit]) & set(g[val])


def test_overlap_detection(tmp_path):
    _write(tmp_path / "a", 20, 0)
    _write(tmp_path / "b", 20, 0)      # mêmes graines -> mêmes images
    _write(tmp_path / "c", 20, 99)
    a, b, c = (load_crops(str(tmp_path / k), verbose=False) for k in "abc")
    assert count_overlap(a, b) == 20 and count_overlap(a, c) == 0


def test_take_subset(tmp_path):
    _write(tmp_path / "a", 40, 0, groups=True)
    c = load_crops(str(tmp_path / "a"), verbose=False)
    s = c.take(np.array([3, 1, 7]))
    assert len(s) == 3 and np.array_equal(s.pre[0], c.pre[3]) and s.meta["img_id"][1] == c.meta["img_id"][1]
