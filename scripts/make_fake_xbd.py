"""Génère un MINI jeu au format xBD (images + JSON + WKT) pour tester tout le code hors Kaggle.
Usage : python scripts/make_fake_xbd.py /tmp/fake_xbd [n_pairs_par_catastrophe]"""
import json
import os
import sys

import cv2
import numpy as np

SUB = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def make(root, per_dis=14, size=256, seed=0):
    rng = np.random.default_rng(seed)
    plan = {"tier1": per_dis, "test": max(3, per_dis // 3), "hold": max(3, per_dis // 3)}
    for part, n in plan.items():
        os.makedirs(f"{root}/{part}/images", exist_ok=True); os.makedirs(f"{root}/{part}/labels", exist_ok=True)
        for dis, dtype in (("hurricane-alpha", "wind"), ("flooding-beta", "flood"), ("wildfire-gamma", "fire")):
            for k in range(n):
                pid = f"{dis}_{k + (0 if part == 'tier1' else 500):08d}"
                bg = cv2.GaussianBlur(rng.integers(60, 140, (size, size, 3)).astype(np.uint8), (0, 0), 6)
                pre, post = bg.copy(), bg.copy()
                feats_pre, feats_post, boxes = [], [], []
                for u in range(int(rng.integers(15, 30))):
                    w, h = int(rng.integers(12, 30)), int(rng.integers(12, 30))
                    x, y = int(rng.integers(2, size - w - 2)), int(rng.integers(2, size - h - 2))
                    if any(abs(x - bx) < 34 and abs(y - by) < 34 for bx, by in boxes):
                        continue
                    boxes.append((x, y))
                    cls = int(rng.choice(4, p=[0.62, 0.14, 0.12, 0.12]))
                    col = np.array([200, 170, 140]) + rng.integers(-20, 20, 3)
                    pre[y:y + h, x:x + w] = col; post[y:y + h, x:x + w] = col
                    roi = post[y:y + h, x:x + w].astype(np.float32)
                    if cls == 1:
                        roi *= 0.85; roi += rng.normal(0, 8, roi.shape)
                    elif cls == 2:
                        roi = roi * 0.6 + rng.normal(0, 25, roi.shape)
                    elif cls == 3:
                        roi = np.full_like(roi, 70) + rng.normal(0, 30, roi.shape)
                    post[y:y + h, x:x + w] = np.clip(roi, 0, 255).astype(np.uint8)
                    wkt = f"POLYGON (({x} {y}, {x + w} {y}, {x + w} {y + h}, {x} {y + h}, {x} {y}))"
                    feats_pre.append({"properties": {"feature_type": "building", "uid": f"u{u}"}, "wkt": wkt})
                    feats_post.append({"properties": {"feature_type": "building", "subtype": SUB[cls], "uid": f"u{u}"}, "wkt": wkt})
                if feats_post:   # un bâtiment non classé
                    feats_post.append({"properties": {"feature_type": "building", "subtype": "un-classified", "uid": "ux"},
                                       "wkt": "POLYGON ((5 5, 9 5, 9 9, 5 9, 5 5))"})
                post = np.clip(post.astype(np.float32) + rng.normal(0, 3, post.shape), 0, 255).astype(np.uint8)
                for tag, img, feats, date in (("pre", pre, feats_pre, "2017-06-01T10:00:00.000Z"), ("post", post, feats_post, "2017-09-10T10:00:00.000Z")):
                    cv2.imwrite(f"{root}/{part}/images/{pid}_{tag}_disaster.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                    meta = {"width": size, "height": size, "gsd": 0.5, "off_nadir_angle": float(rng.uniform(0, 30)),
                            "sun_elevation": float(rng.uniform(30, 70)), "sun_azimuth": 150.0, "target_azimuth": 90.0,
                            "disaster": dis, "disaster_type": dtype, "capture_date": date, "sensor": "WV02"}
                    with open(f"{root}/{part}/labels/{pid}_{tag}_disaster.json", "w") as f:
                        json.dump({"features": {"xy": feats, "lng_lat": []}, "metadata": meta}, f)
    return root


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake_xbd", int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    print("ok")
