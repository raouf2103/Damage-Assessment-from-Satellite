"""Build one row per building from the xBD post-disaster label files.

Usage:  python -m src.build_index --root /kaggle/input --out data/index.csv
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
from .config import DATA_ROOT, INDEX_CSV, IMG_SIZE

NAME = re.compile(r"^(?P<event>.+)_(?P<id>\d{8})_(?P<when>pre|post)_disaster\.(?P<ext>png|json)$")
NUM = re.compile(r"(-?\d+\.?\d*)\s+(-?\d+\.?\d*)")
SPLITS = {"train", "test", "hold"}


def bbox_from_wkt(wkt):
    pts = [(float(a), float(b)) for a, b in NUM.findall(wkt)]
    xs, ys = zip(*pts)
    return min(xs), min(ys), max(xs), max(ys)


def build_index(root):
    images, labels = {}, {}
    for f in Path(root).rglob("*"):
        m = NAME.match(f.name) if f.is_file() else None
        if not m:
            continue
        split = next((p for p in f.parts if p in SPLITS), None)
        if split is None:
            continue
        key = (split, m["event"], m["id"])
        if m["ext"] == "png" and f.parent.name == "images":
            images[key + (m["when"],)] = str(f)
        elif m["ext"] == "json" and m["when"] == "post":
            labels[key] = f
    rows = []
    for (split, event, id_), jf in labels.items():
        pre, post = images.get((split, event, id_, "pre")), images.get((split, event, id_, "post"))
        if pre is None or post is None:
            continue
        feats = json.loads(jf.read_text()).get("features", {}).get("xy", [])
        for ft in feats:
            pr = ft["properties"]
            if pr.get("feature_type") != "building":
                continue
            x0, y0, x1, y1 = bbox_from_wkt(ft["wkt"])
            rows.append(dict(split=split, event=event, image=f"{event}_{id_}", uid=pr.get("uid"),
                             subtype=pr.get("subtype", "none"), x0=x0, y0=y0, x1=x1, y1=y1,
                             pre_path=pre, post_path=post))
    df = pd.DataFrame(rows)
    df["side"] = pd.concat([df.x1 - df.x0, df.y1 - df.y0], axis=1).max(axis=1)
    df["border"] = (df.x0 <= 0) | (df.y0 <= 0) | (df.x1 >= IMG_SIZE - 1) | (df.y1 >= IMG_SIZE - 1)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DATA_ROOT))
    ap.add_argument("--out", default=str(INDEX_CSV))
    a = ap.parse_args()
    df = build_index(a.root)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} buildings -> {a.out}")
    print(pd.crosstab(df.subtype, df.split, margins=True))
