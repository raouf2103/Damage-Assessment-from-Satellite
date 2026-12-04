import json

import numpy as np
import pytest

pytest.importorskip("shapely")
from xbd.localization import (PixelScorer, connected_boxes, damage_map, iou_dice, list_pairs, parse_label, predict_class_map,
                              rasterize_buildings, rasterize_damage)

SQ = lambda x, y, s: f"POLYGON (({x} {y}, {x+s} {y}, {x+s} {y+s}, {x} {y+s}, {x} {y}))"


def _label(path, feats):
    path.write_text(json.dumps({"features": {"xy": [{"wkt": w, "properties": {"subtype": s}} for w, s in feats]}}))


def test_rasterize_and_parse(tmp_path):
    p = tmp_path / "l.json"
    _label(p, [(SQ(10, 10, 20), "minor-damage"), (SQ(50, 50, 10), "destroyed"), (SQ(80, 80, 5), "un-classified")])
    feats = parse_label(str(p))
    m = rasterize_buildings(feats, size=100)
    assert m.shape == (100, 100) and 300 < m.sum() < 600
    d = rasterize_damage(feats, size=100)
    assert d[20, 20] == 2 and d[55, 55] == 4 and d[82, 82] == 0 and d[0, 0] == 0


def test_boxes_and_metrics():
    m = np.zeros((100, 100), np.uint8)
    m[10:30, 10:30] = 1
    m[60:70, 60:90] = 1
    m[95, 95] = 1                                   # bruit < min_area
    boxes = connected_boxes(m, min_area=40)
    assert len(boxes) == 2
    iou, dice = iou_dice(m, m)
    assert iou == pytest.approx(1.0) and dice == pytest.approx(1.0)
    half = m.copy(); half[:, 50:] = 0
    assert iou_dice(half, m)[0] < 1.0


def test_damage_map_colours_each_building():
    pre = np.full((100, 100, 3), 100, np.uint8)
    post = pre.copy()
    mask = np.zeros((100, 100), np.uint8)
    mask[10:30, 10:30] = 1
    mask[60:80, 60:80] = 1
    out, classes = damage_map(pre, post, mask, lambda a, b: [0, 3] if len(a) == 2 else [0])
    assert len(classes) == 2 and not np.array_equal(out, post)
    assert out[20, 20].tolist() != out[70, 70].tolist()


def test_list_pairs(tmp_path):
    (tmp_path / "images").mkdir(); (tmp_path / "labels").mkdir()
    for n in ("pre", "post"):
        (tmp_path / "images" / f"x_{n}_disaster.png").write_bytes(b"")
        _label(tmp_path / "labels" / f"x_{n}_disaster.json", [])
    assert [p["id"] for p in list_pairs(str(tmp_path))] == ["x"]


def test_predict_class_map_and_pixel_scorer():
    pre = np.full((128, 128, 3), 90, np.uint8); post = pre.copy()
    mask = np.zeros((128, 128), np.uint8); mask[10:30, 10:30] = 1; mask[70:100, 60:90] = 1
    cm = predict_class_map(pre, post, mask, lambda a, b: [1 for _ in a], size=32, min_area=40)
    assert set(np.unique(cm)) == {0, 2} and cm[20, 20] == 2 and cm[0, 0] == 0
    gt = cm.copy()
    sc = PixelScorer(); sc.update(cm, gt)
    r = sc.result()
    assert r["f1_loc"] == 1.0 and r["per_class"]["minor-damage"] == 1.0 and np.isnan(r["per_class"]["no-damage"])
    assert r["score"] == __import__("pytest").approx(1.0)
    bad = PixelScorer(); bad.update(np.zeros_like(cm), gt)
    assert bad.result()["f1_loc"] == 0.0 and bad.result()["score"] < 0.01
