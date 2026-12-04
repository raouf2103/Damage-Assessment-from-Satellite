import json

import cv2
import numpy as np
import pytest

pytest.importorskip("shapely")
from xbd.crops import (build_building_table, disaster_of, extract_crops, index_pairs, load_crop_arrays, sample_natural,
                       sample_per_class)
from xbd.geometry import crop_building

SQ = lambda x, y, s: f"POLYGON (({x} {y}, {x+s} {y}, {x+s} {y+s}, {x} {y+s}, {x} {y}))"


def _make_part(root, part, n_pairs, seed=0):
    rng = np.random.default_rng(seed)
    (root / part / "images").mkdir(parents=True); (root / part / "labels").mkdir(parents=True)
    for k in range(n_pairs):
        base = f"ev-one_{k:08d}"
        pre = np.full((256, 256, 3), 60, np.uint8)
        post = pre.copy()
        feats = []
        for i, (x, y, cls) in enumerate([(30, 30, "no-damage"), (120, 40, "minor-damage"), (60, 150, "major-damage"), (170, 170, "destroyed")]):
            cv2.rectangle(post, (x, y), (x + 24, y + 24), (250, 250, 250), -1)          # bâtiment visible sur l'image « après »
            feats.append({"wkt": SQ(x, y, 24), "properties": {"subtype": cls, "uid": f"{k}-{i}"}})
        feats.append({"wkt": SQ(5, 5, 6), "properties": {"subtype": "un-classified"}})
        cv2.imwrite(str(root / part / "images" / f"{base}_pre_disaster.png"), pre)
        cv2.imwrite(str(root / part / "images" / f"{base}_post_disaster.png"), post)
        for side in ("pre", "post"):
            (root / part / "labels" / f"{base}_{side}_disaster.json").write_text(json.dumps({"features": {"xy": feats}}))


def test_disaster_of():
    assert disaster_of("hurricane-harvey_00000012") == "hurricane-harvey"


def test_crop_building_center_and_edges():
    img = np.zeros((200, 200, 3), np.uint8); img[80:120, 80:120] = 255
    c = crop_building(img, (80, 80, 120, 120), size=64, pad=0.5)
    assert c.shape == (64, 64, 3) and c[32, 32].mean() > 200 and c[2, 2].mean() < 30
    edge = crop_building(img, (0, 0, 10, 10), size=64, pad=0.5)               # bâtiment au coin : pas d'erreur
    assert edge.shape == (64, 64, 3)


def test_table_sampling_and_extraction(tmp_path):
    root = tmp_path / "xbd"
    _make_part(root, "tier1", 6); _make_part(root, "test", 3, seed=1)
    pairs = index_pairs(str(root), {"train": ["tier1"], "test": ["test"]})
    assert len(pairs) == 9
    df, idx = build_building_table(pairs, n_jobs=1)
    assert len(df) == 9 * 4 and set(df["cls"]) == {0, 1, 2, 3} and set(df["disaster"]) == {"ev-one"}      # « un-classified » ignoré
    tr = df[df["split"] == "train"].reset_index(drop=True)
    bal = sample_per_class(tr, 3, seed=0)
    assert bal["cls"].value_counts().tolist() == [3, 3, 3, 3]
    assert len(sample_natural(tr, 5, seed=0)) == 5

    c = extract_crops(bal, idx, str(tmp_path / "crops" / "fit"), size=32, pad=0.5, n_threads=2)
    assert c.pre.shape == (12, 32, 32, 3) and c.post.shape == (12, 32, 32, 3) and len(c.y) == 12
    assert c.post[0][16, 16].mean() > 200 > c.pre[0][16, 16].mean()          # le bâtiment est visible après, pas avant
    re = load_crop_arrays(str(tmp_path / "crops" / "fit"))
    assert np.array_equal(re.y, bal["cls"].to_numpy()) and list(re.meta["disaster"][:1]) == ["ev-one"]


def test_max_pairs_per_part(tmp_path):
    root = tmp_path / "xbd"; _make_part(root, "tier1", 8)
    assert len(index_pairs(str(root), {"train": ["tier1"]}, max_pairs_per_part=3)) == 3


def test_sample_per_class_is_balanced_on_rarest_class():
    import pandas as pd
    df = pd.DataFrame({"cls": [0] * 50 + [1] * 30 + [2] * 8 + [3] * 20, "pair_id": "p", "part": "t"})
    out = sample_per_class(df, 25, seed=0)
    assert out["cls"].value_counts().to_dict() == {0: 8, 1: 8, 2: 8, 3: 8}
    unbalanced = sample_per_class(df, 25, seed=0, balance=False)
    assert unbalanced["cls"].value_counts().sort_index().tolist() == [25, 25, 8, 20]
