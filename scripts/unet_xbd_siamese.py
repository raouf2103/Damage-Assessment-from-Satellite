#!/usr/bin/env python3
"""Siamese U-Net for xBD building damage segmentation (specialized module: semantic segmentation).

Pattern Recognition project, M2 I2A, UMBB.

Pipeline (top to bottom, cells marked with `# %%` so it also runs as a notebook in VS Code / Jupytext):
  0-6   config, data index, polygons -> masks, datasets, model, loss, metrics, TTA inference
  7     training (AdamW, EMA, fp16)                       -> skipped with --skip-train
  8     final evaluation: threshold on hold, test read once
  9     save results (json + png)
  11    post-hoc prior correction of the class probabilities (no retraining)

Examples
  python unet_xbd_siamese.py --root /kaggle/input --out /kaggle/working/unet
  python unet_xbd_siamese.py --debug                       # tiny smoke test
  python unet_xbd_siamese.py --skip-train --out runs/unet  # reuse runs/unet/best_ema.pt

Requirements: torch, torchvision, opencv-python, shapely, numpy, matplotlib.
"""
import matplotlib
matplotlib.use("Agg")   # script mode: figures are saved to --out, never shown


# %% [markdown]
# # Siamese U-Net for xBD building damage segmentation
#
# Pattern Recognition project, M2 I2A, UMBB. **Specialized module: semantic segmentation.**
#
# The main pipeline classifies one building crop at a time and takes the building outlines as given. This notebook
# removes that assumption: a single network reads the full **before** and **after** images and outputs, for every pixel,
# `background / no-damage / minor / major / destroyed`.
#
# **Design**
#
# | Piece | Choice | Why |
# |---|---|---|
# | Encoder | ResNet34 (ImageNet), **shared** between before and after, run on one batch of 2B images | same features for both dates, BatchNorm sees both |
# | Fusion | at each of the 5 scales: `[a, b, b-a, abs(b-a)]` -> conv -> scSE attention | the change signal is what carries damage |
# | Decoder | U-Net with scSE blocks, plus a light **full-resolution skip** from the raw 6 channels | small buildings (median ~37 px) need fine detail |
# | Heads | 5-class damage head **and** a binary building head | localization and damage are two different problems |
# | Loss | weighted CE + Dice on damage classes + BCE/Dice on the building head | extreme class imbalance |
# | Sampling | 70% of the crops are centred on a building drawn with inverse-frequency weights | minor/major/destroyed are rare |
# | Training | AdamW, 2 learning rates, warm-up + cosine, fp16, gradient clipping, **EMA** weights | |
# | Inference | 8-fold dihedral TTA, building threshold tuned on `hold` | |
# | Evaluation | pixel-level xView2-style score **and** building-level macro-F1 inside the ground-truth footprints | the second one is comparable to the crop classifier |
#
# **Protocol:** official split. Train on `train`, model selection and threshold on `hold`, `test` read once at the end.
#
# **Honest caveat:** the building-level number is *not* identical to the classifier's number (the classifier drops
# crops with black no-data pixels, this notebook does not). Report it as "comparable", not "equal".

# %% [markdown]
# ## 0. Configuration

# %%
import os, sys, json, glob, time, math, random, pickle, copy, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np

CFG = dict(
    DEBUG=False,                     # True = tiny smoke test (a few images, 2 short epochs). Set False for the real run.
    ROOT="/kaggle/input",            # searched recursively for xBD images/labels
    OUT="/kaggle/working/unet",
    SEED=42,
    ENCODER="resnet34",              # resnet18 / resnet34 / resnet50
    PRETRAINED=True,                 # needs internet for the ImageNet weights, falls back to random init otherwise
    CROP=512, BATCH=6, WORKERS=4,
    EPOCHS=30, STEPS_PER_EPOCH=400,  # 12,000 steps in total
    LR_ENC=1e-4, LR_DEC=1e-3, WD=1e-4, CLIP=1.0,
    P_FOCUS=0.7,                     # share of crops centred on a (rare-class-weighted) building
    FOCUS_POWER=0.75,                # focus sampling weight = count^-FOCUS_POWER (0 = no rebalancing)
    CW_POWER=0.5,                    # CE class weight = pixel_freq^-CW_POWER (0 = no weights)
    EMA_DECAY=0.999,
    W_DICE=1.0, W_LOC=0.5,
    N_VAL_IMAGES=150,                # hold images used after each epoch (no TTA)
    THRS=[0.3, 0.4, 0.5, 0.6],       # building-probability thresholds tried on hold
    TIME_BUDGET_H=7.0,
)
import argparse
_ap = argparse.ArgumentParser(description="Siamese U-Net on xBD")
_ap.add_argument("--root", help="folder searched recursively for xBD images and labels")
_ap.add_argument("--out", help="output folder (checkpoints, logs, figures, json)")
_ap.add_argument("--debug", action="store_true", help="tiny smoke test")
_ap.add_argument("--epochs", type=int)
_ap.add_argument("--skip-train", action="store_true", help="load best_ema.pt and train_log.json from --out")
ARGS, _ = _ap.parse_known_args()
if ARGS.root: CFG["ROOT"] = ARGS.root
if ARGS.out: CFG["OUT"] = ARGS.out
if ARGS.debug: CFG["DEBUG"] = True
if ARGS.epochs: CFG["EPOCHS"] = ARGS.epochs
if CFG["DEBUG"]:
    CFG.update(EPOCHS=2, STEPS_PER_EPOCH=15, N_VAL_IMAGES=6, BATCH=4, WORKERS=2)
    DEBUG_N = dict(train=40, hold=8, test=8)

os.makedirs(CFG["OUT"], exist_ok=True)
random.seed(CFG["SEED"]); np.random.seed(CFG["SEED"])
CLASS_NAMES = ["background", "no-damage", "minor", "major", "destroyed"]
print(json.dumps(CFG, indent=1))

# %% [markdown]
# ## 1. Imports and device

# %%
import cv2
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

torch.manual_seed(CFG["SEED"])
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEV.type == "cuda"
cv2.setNumThreads(0)
print("torch", torch.__version__, "| device", DEV, "| gpus", torch.cuda.device_count())

# %% [markdown]
# ## 2. Find the image pairs and parse the building polygons
#
# The index is built by file name, so it does not depend on the exact folder layout of the Kaggle copy.
# `*_post_disaster.json` holds the damage subtype of every building (`xy` = pixel coordinates).

# %%
LABEL_MAP = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}   # anything else -> 255 (ignored)
SPLITS = ("train", "test", "hold")


def find_pairs(root):
    files = {}
    for p in Path(root).rglob("*"):
        if p.suffix in (".png", ".json"):
            files[p.name] = p
    pairs = []
    for name, jp in files.items():
        if not name.endswith("_post_disaster.json"):
            continue
        stem = name[: -len("_post_disaster.json")]
        pre, post = files.get(stem + "_pre_disaster.png"), files.get(stem + "_post_disaster.png")
        if pre is None or post is None:
            continue
        split = next((s for s in SPLITS if s in jp.parts or s in pre.parts), "unknown")
        pairs.append(dict(stem=stem, split=split, pre=str(pre), post=str(post), label=str(jp),
                          event=stem.rsplit("_", 1)[0]))
    return sorted(pairs, key=lambda d: d["stem"])


def parse_buildings(json_path):
    # returns [(Nx2 float32 polygon in pixels, label in {1..4, 255})]
    from shapely import wkt
    d = json.load(open(json_path))
    out = []
    for f in d["features"]["xy"]:
        pr = f.get("properties", {})
        if pr.get("feature_type") != "building":
            continue
        lab = LABEL_MAP.get(pr.get("subtype"), 255)
        try:
            g = wkt.loads(f["wkt"])
        except Exception:
            continue
        for pg in (list(g.geoms) if g.geom_type == "MultiPolygon" else [g]):
            if not pg.is_empty:
                out.append((np.asarray(pg.exterior.coords, dtype=np.float32), lab))
    return out


def rasterize(buildings, h, w):
    m = np.zeros((h, w), np.uint8)
    for coords, lab in buildings:
        cv2.fillPoly(m, [np.round(coords).astype(np.int32)], int(lab))
    return m


pairs = find_pairs(CFG["ROOT"])
assert len(pairs) > 0, "No xBD pairs found: check CFG['ROOT'] (look at !ls /kaggle/input)"
print(len(pairs), "pairs |", {s: sum(p['split'] == s for p in pairs) for s in SPLITS + ("unknown",)})
print("events:", sorted({p['event'] for p in pairs}))

# %%
cache_file = Path(CFG["OUT"]) / "buildings_cache.pkl"
cache = pickle.load(open(cache_file, "rb")) if cache_file.exists() else {}
t0 = time.time()
todo = [p for p in pairs if p["stem"] not in cache]
if CFG["DEBUG"]:
    keep = []
    for s in SPLITS:
        keep += [p for p in pairs if p["split"] == s][: DEBUG_N[s]]
    pairs, todo = keep, [p for p in keep if p["stem"] not in cache]
for i, p in enumerate(todo):
    cache[p["stem"]] = parse_buildings(p["label"])
    if i % 500 == 0:
        print(f"parsed {i}/{len(todo)}  ({time.time()-t0:.0f}s)")
if not CFG["DEBUG"]:
    pickle.dump(cache, open(cache_file, "wb"))
for p in pairs:
    p["buildings"] = cache[p["stem"]]

by_split = {s: [p for p in pairs if p["split"] == s] for s in SPLITS}
n_b = {s: sum(len(p["buildings"]) for p in v) for s, v in by_split.items()}
print({s: (len(v), n_b[s]) for s, v in by_split.items()}, "(images, buildings)")

# %% [markdown]
# ### Sanity check: do the polygons line up with the images?

# %%
PALETTE = np.array([[0, 0, 0], [60, 200, 60], [240, 220, 40], [250, 140, 20], [220, 30, 30]], np.uint8)


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def colorize(m):
    m = m.copy(); m[m == 255] = 0
    return PALETTE[m]


sample = [p for p in by_split["train"] if len(p["buildings"]) > 40][:3]
fig, ax = plt.subplots(len(sample), 3, figsize=(13, 4.3 * len(sample)))
ax = np.atleast_2d(ax)
for r, p in enumerate(sample):
    pre, post = read_rgb(p["pre"]), read_rgb(p["post"])
    m = rasterize(p["buildings"], *post.shape[:2])
    over = post.copy(); b = m > 0
    over[b] = (0.55 * over[b] + 0.45 * colorize(m)[b]).astype(np.uint8)
    for a, im, t in zip(ax[r], [pre, post, over], ["before", "after", "after + ground truth"]):
        a.imshow(im); a.set_title(f"{p['stem']}  {t}", fontsize=8); a.axis("off")
plt.tight_layout(); plt.show()

# class balance in pixels and in buildings (train)
px = np.zeros(5)
for p in by_split["train"][:300]:
    m = rasterize(p["buildings"], 1024, 1024)
    px += np.bincount(m[m != 255].ravel(), minlength=5)
bl = np.bincount([l for p in by_split["train"] for _, l in p["buildings"] if l != 255], minlength=5)
print("pixel share :", dict(zip(CLASS_NAMES, np.round(px / px.sum(), 4))))
print("building n  :", dict(zip(CLASS_NAMES[1:], bl[1:])))

# %% [markdown]
# ## 3. Datasets
#
# * **Train:** random 512 px crops. With probability `P_FOCUS` the crop is centred (with jitter) on a building sampled
#   with weight `count^-0.75` of its class, so minor/major/destroyed are seen far more often than their pixel share.
#   Same dihedral transform on before, after and mask; independent mild brightness/contrast jitter on each date.
# * **Eval:** the full 1024 x 1024 image, no augmentation.

# %%
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(x):
    return torch.from_numpy(np.ascontiguousarray(((x.astype(np.float32) / 255.0) - MEAN) / STD).transpose(2, 0, 1))


def dihedral_np(x, k):
    x = np.rot90(x, k % 4, axes=(0, 1))
    return np.flip(x, axis=1) if k >= 4 else x


def jitter(x):
    if np.random.rand() < 0.8:
        x = np.clip(x.astype(np.float32) * np.random.uniform(0.9, 1.1) + np.random.uniform(-10, 10), 0, 255)
    return x


def worker_init(wid):
    np.random.seed((torch.initial_seed() + wid) % (2 ** 32)); random.seed((torch.initial_seed() + wid) % (2 ** 32))


class XBDTrain(Dataset):
    def __init__(self, items, crop, n_samples, p_focus):
        self.items, self.crop, self.n, self.p = items, crop, n_samples, p_focus
        bi, cx, cy, lab = [], [], [], []
        for i, it in enumerate(items):
            for coords, l in it["buildings"]:
                if l in (1, 2, 3, 4):
                    c = coords.mean(0); bi.append(i); cx.append(c[0]); cy.append(c[1]); lab.append(l)
        self.bi, self.cx, self.cy, self.lab = map(np.array, (bi, cx, cy, lab))
        cnt = np.bincount(self.lab, minlength=5)[1:].astype(np.float64)
        w = (1.0 / np.maximum(cnt, 1)) ** CFG["FOCUS_POWER"]
        pb = w[self.lab - 1] if len(self.lab) else np.array([])
        self.cdf = np.cumsum(pb)

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        if len(self.bi) and np.random.rand() < self.p:
            j = min(int(np.searchsorted(self.cdf, np.random.rand() * self.cdf[-1])), len(self.bi) - 1)
            it = self.items[self.bi[j]]
            cx, cy = self.cx[j], self.cy[j]
            s = self.crop / 3
            cx += np.random.uniform(-s, s); cy += np.random.uniform(-s, s)
        else:
            it = self.items[np.random.randint(len(self.items))]
            cx = cy = None
        pre, post = read_rgb(it["pre"]), read_rgb(it["post"])
        H, W = post.shape[:2]
        mask = rasterize(it["buildings"], H, W)
        c = self.crop
        if cx is None:
            x0, y0 = np.random.randint(0, W - c + 1), np.random.randint(0, H - c + 1)
        else:
            x0 = int(np.clip(round(cx - c / 2), 0, W - c)); y0 = int(np.clip(round(cy - c / 2), 0, H - c))
        sl = (slice(y0, y0 + c), slice(x0, x0 + c))
        pre, post, mask = pre[sl], post[sl], mask[sl]
        k = np.random.randint(8)
        pre, post, mask = dihedral_np(pre, k), dihedral_np(post, k), dihedral_np(mask, k)
        return to_tensor(jitter(pre)), to_tensor(jitter(post)), torch.from_numpy(np.ascontiguousarray(mask)).long()


class XBDFull(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        pre, post = read_rgb(it["pre"]), read_rgb(it["post"])
        mask = rasterize(it["buildings"], *post.shape[:2])
        return to_tensor(pre), to_tensor(post), torch.from_numpy(mask).long(), i


train_items = by_split["train"]
rng = random.Random(CFG["SEED"])
hold_all = list(by_split["hold"]); rng.shuffle(hold_all)
hold_val = hold_all[: CFG["N_VAL_IMAGES"]]            # per-epoch monitoring
n_train = CFG["EPOCHS"] * CFG["STEPS_PER_EPOCH"] * CFG["BATCH"]
train_ds = XBDTrain(train_items, CFG["CROP"], CFG["STEPS_PER_EPOCH"] * CFG["BATCH"], CFG["P_FOCUS"])
train_dl = DataLoader(train_ds, batch_size=CFG["BATCH"], num_workers=CFG["WORKERS"], drop_last=True,
                      worker_init_fn=worker_init, pin_memory=USE_AMP,
                      persistent_workers=CFG["WORKERS"] > 0)
print("train images", len(train_items), "| focus buildings", len(train_ds.bi), "| val images", len(hold_val))

# %% [markdown]
# ## 4. Model: siamese U-Net with change fusion and scSE attention

# %%
class SCSE(nn.Module):
    # concurrent spatial and channel squeeze-and-excitation
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 8)
        self.cse = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, h, 1), nn.ReLU(True), nn.Conv2d(h, c, 1), nn.Sigmoid())
        self.sse = nn.Sequential(nn.Conv2d(c, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Encoder(nn.Module):
    CH = {"resnet18": [64, 64, 128, 256, 512], "resnet34": [64, 64, 128, 256, 512], "resnet50": [64, 256, 512, 1024, 2048]}

    def __init__(self, name, pretrained):
        super().__init__()
        try:
            m = getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)
        except Exception as e:
            print("pretrained weights unavailable (", type(e).__name__, ") -> random init")
            m = getattr(torchvision.models, name)(weights=None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool, self.l1, self.l2, self.l3, self.l4 = m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4
        self.channels = self.CH[name]

    def forward(self, x):
        f1 = self.stem(x)                 # stride 2
        f2 = self.l1(self.pool(f1))       # 4
        f3 = self.l2(f2)                  # 8
        f4 = self.l3(f3)                  # 16
        f5 = self.l4(f4)                  # 32
        return [f1, f2, f3, f4, f5]


class Fuse(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = cbr(4 * c, c)
        self.att = SCSE(c)

    def forward(self, a, b):
        d = b - a
        return self.att(self.conv(torch.cat([a, b, d, d.abs()], 1)))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c1, self.c2, self.att = cbr(cin + cskip, cout), cbr(cout, cout), SCSE(cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.att(self.c2(self.c1(torch.cat([x, skip], 1))))


class SiameseUNet(nn.Module):
    def __init__(self, name="resnet34", pretrained=True, dec=(256, 128, 64, 48), n_cls=5):
        super().__init__()
        self.enc = Encoder(name, pretrained)
        ch = self.enc.channels
        self.fuse = nn.ModuleList([Fuse(c) for c in ch])
        self.up4 = Up(ch[4], ch[3], dec[0])      # 32 -> 16
        self.up3 = Up(dec[0], ch[2], dec[1])     # 16 -> 8
        self.up2 = Up(dec[1], ch[1], dec[2])     # 8  -> 4
        self.up1 = Up(dec[2], ch[0], dec[3])     # 4  -> 2
        self.full = nn.Sequential(cbr(6, 16), cbr(16, 16))                 # full-resolution skip from the raw pixels
        self.up0 = Up(dec[3], 16, 32)            # 2 -> 1
        self.seg = nn.Conv2d(32, n_cls, 1)
        self.loc = nn.Conv2d(32, 1, 1)

    def forward(self, pre, post):
        B = pre.shape[0]
        fa, fb = [], []
        for f in self.enc(torch.cat([pre, post], 0)):    # one pass, shared weights, BatchNorm sees both dates
            a, b = f[:B], f[B:]
            fa.append(a); fb.append(b)
        f = [fu(a, b) for fu, a, b in zip(self.fuse, fa, fb)]
        x = self.up4(f[4], f[3]); x = self.up3(x, f[2]); x = self.up2(x, f[1]); x = self.up1(x, f[0])
        x = self.up0(x, self.full(torch.cat([pre, post], 1)))
        return {"seg": self.seg(x), "loc": self.loc(x)}


model = SiameseUNet(CFG["ENCODER"], CFG["PRETRAINED"]).to(DEV)
n_par = sum(p.numel() for p in model.parameters()) / 1e6
with torch.no_grad():
    o = model.eval()(torch.zeros(2, 3, 128, 128, device=DEV), torch.zeros(2, 3, 128, 128, device=DEV))
print(f"{n_par:.1f} M parameters | output", tuple(o["seg"].shape), tuple(o["loc"].shape))

# %% [markdown]
# ## 5. Loss, EMA, metrics
#
# Pixels of `un-classified` buildings (label 255) are ignored by the damage loss but count as "building" in the
# localization target.
#
# **Pixel metrics (xView2-style, approximate):** localization F1 (building vs not) and damage F1 per class 1-4, combined as
# `0.3 * loc_F1 + 0.7 * harmonic_mean(damage F1)`. This follows the challenge definition but is not the official scorer.
#
# **Building-level metric:** for each ground-truth polygon not touching the image border, average the predicted class
# probabilities inside it and take the arg-max among the 4 damage classes. This is the same task as the crop classifier.

# %%
class DamageLoss(nn.Module):
    def __init__(self, class_w, w_dice, w_loc):
        super().__init__()
        self.register_buffer("cw", torch.tensor(class_w, dtype=torch.float32))
        self.w_dice, self.w_loc = w_dice, w_loc

    def forward(self, out, y):
        logits = out["seg"].float()
        ce = F.cross_entropy(logits, y, weight=self.cw, ignore_index=255)
        valid = (y != 255)
        yy = torch.where(valid, y, torch.zeros_like(y))
        oh = F.one_hot(yy, 5).permute(0, 3, 1, 2).float()
        v = valid.unsqueeze(1).float()
        p = logits.softmax(1)
        inter = (p * oh * v).sum((0, 2, 3)); den = ((p + oh) * v).sum((0, 2, 3))
        dice = (1 - (2 * inter + 1) / (den + 1))[1:].mean()
        loc, tgt = out["loc"].float().squeeze(1), (y > 0).float()        # 255 counts as building
        pl = loc.sigmoid()
        dloc = 1 - (2 * (pl * tgt).sum() + 1) / (pl.sum() + tgt.sum() + 1)
        return ce + self.w_dice * dice + self.w_loc * (F.binary_cross_entropy_with_logits(loc, tgt) + dloc)


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, m in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


# class weights from pixel frequencies (sqrt inverse, background capped)
freq = np.maximum(px / px.sum(), 1e-6)
cw = freq ** -CFG["CW_POWER"]; cw = cw / cw[1:].mean(); cw[0] = min(cw[0], 0.5)
print("class weights:", dict(zip(CLASS_NAMES, np.round(cw, 2))))
loss_fn = DamageLoss(list(cw), CFG["W_DICE"], CFG["W_LOC"]).to(DEV)


def f1_from_cm(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def summarize_pixels(cm, loc):
    f1 = f1_from_cm(cm)
    iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
    harm = 4.0 / np.sum(1.0 / np.maximum(f1[1:], 1e-6))
    loc_f1 = 2 * loc["tp"] / max(2 * loc["tp"] + loc["fp"] + loc["fn"], 1)
    return dict(loc_f1=float(loc_f1), dmg_f1_harmonic=float(harm), xview2_score=float(0.3 * loc_f1 + 0.7 * harm),
                f1=dict(zip(CLASS_NAMES, map(float, f1))), iou=dict(zip(CLASS_NAMES, map(float, iou))))


def summarize_buildings(gt, pred):
    gt, pred = np.asarray(gt), np.asarray(pred)
    if len(gt) == 0:
        return dict(n=0, macro_f1=float("nan"), accuracy=float("nan"), f1=[float("nan")] * 4, cm=np.zeros((4, 4), int))
    cm = np.bincount((gt - 1) * 4 + (pred - 1), minlength=16).reshape(4, 4)
    f1 = f1_from_cm(cm)
    f1[cm.sum(1) == 0] = np.nan                      # classes absent from the ground truth (small events) are not averaged
    return dict(n=int(len(gt)), macro_f1=float(np.nanmean(f1)), accuracy=float(np.diag(cm).sum() / cm.sum()),
                f1=list(map(float, f1)), cm=cm)


def building_predictions(prob_dmg, buildings, drop_border=True):
    # prob_dmg: (4,H,W) float array of P(class 1..4). Returns (gt labels, predicted labels) in 1..4
    _, H, W = prob_dmg.shape
    g, p = [], []
    for coords, lab in buildings:
        if lab == 255:
            continue
        c = np.round(coords).astype(np.int32)
        x0, y0 = c.min(0); x1, y1 = c.max(0) + 1
        if drop_border and (x0 <= 0 or y0 <= 0 or x1 >= W or y1 >= H):
            continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [c - np.array([x0, y0], np.int32)], 1)
        sel = m.astype(bool)
        if not sel.any():
            continue
        mean = prob_dmg[:, y0:y1, x0:x1][:, sel].astype(np.float32).mean(1)
        g.append(lab); p.append(int(mean.argmax()) + 1)
    return g, p

# %% [markdown]
# ## 6. Inference with test-time augmentation and evaluation

# %%
def dih(x, k):
    x = torch.rot90(x, k % 4, (2, 3))
    return torch.flip(x, (3,)) if k >= 4 else x


def dih_inv(x, k):
    if k >= 4:
        x = torch.flip(x, (3,))
    return torch.rot90(x, -(k % 4), (2, 3))


@torch.no_grad()
def predict_probs(net, pre, post, tta):
    ks = range(8) if tta else [0]
    seg = loc = 0
    for k in ks:
        with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=USE_AMP):
            o = net(dih(pre, k), dih(post, k))
        seg = seg + dih_inv(o["seg"].float().softmax(1), k)
        loc = loc + dih_inv(o["loc"].float().sigmoid(), k)
    return seg / len(ks), loc / len(ks)


def combine(seg, loc, thr):
    dmg = seg[:, 1:].argmax(1) + 1
    return torch.where(loc[:, 0] > thr, dmg, torch.zeros_like(dmg))


@torch.no_grad()
def evaluate(net, items, tta=False, thrs=(0.5,), buildings=True, desc=""):
    net.eval()
    dl = DataLoader(XBDFull(items), batch_size=2, num_workers=CFG["WORKERS"], shuffle=False)
    cms = {t: np.zeros((5, 5), np.int64) for t in thrs}
    locs = {t: dict(tp=0, fp=0, fn=0) for t in thrs}
    gt_all, pr_all, per_event = [], [], defaultdict(lambda: ([], []))
    for pre, post, mask, idx in dl:
        pre, post, mask = pre.to(DEV), post.to(DEV), mask.to(DEV)
        seg, loc = predict_probs(net, pre, post, tta)
        valid = mask != 255
        gtb = mask > 0
        for t in thrs:
            pred = combine(seg, loc, t)
            cms[t] += torch.bincount((mask[valid] * 5 + pred[valid]), minlength=25).reshape(5, 5).cpu().numpy()
            pb = pred > 0
            locs[t]["tp"] += int((pb & gtb).sum()); locs[t]["fp"] += int((pb & ~gtb).sum()); locs[t]["fn"] += int((~pb & gtb).sum())
        if buildings:
            pd_ = seg[:, 1:].cpu().numpy()
            for b, i in enumerate(idx.tolist()):
                g, p = building_predictions(pd_[b], items[i]["buildings"])
                gt_all += g; pr_all += p
                per_event[items[i]["event"]][0].extend(g); per_event[items[i]["event"]][1].extend(p)
    res = {t: summarize_pixels(cms[t], locs[t]) for t in thrs}
    out = dict(pixel=res, cm={t: cms[t] for t in thrs})
    if buildings:
        out["building"] = summarize_buildings(gt_all, pr_all)
        out["per_event"] = {e: summarize_buildings(*v) for e, v in sorted(per_event.items())}
    return out

# %% [markdown]
# ## 7. Training
#
# Runs for `EPOCHS` x `STEPS_PER_EPOCH` steps (or until the time budget). After each epoch the **EMA** weights are
# evaluated on a fixed subset of `hold` and the best checkpoint (xView2-style score) is kept. The log is saved as JSON so
# it can be pasted into `docs/experiments_log.md`.

# %%
def run_training():
    enc_ids = {id(p) for p in model.enc.parameters()}
    opt = torch.optim.AdamW([{"params": list(model.enc.parameters()), "lr": CFG["LR_ENC"]},
                             {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": CFG["LR_DEC"]}],
                            weight_decay=CFG["WD"])
    total = CFG["EPOCHS"] * CFG["STEPS_PER_EPOCH"]; warm = max(1, min(300, total // 10))
    lam = lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ema = EMA(model, CFG["EMA_DECAY"])
    hist, best, t0, step = [], -1.0, time.time(), 0
    for ep in range(1, CFG["EPOCHS"] + 1):
        model.train(); run = 0.0; n = 0
        for pre, post, y in train_dl:
            pre, post, y = pre.to(DEV, non_blocking=True), post.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=USE_AMP):
                out = model(pre, post)
            loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), CFG["CLIP"])
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            run += loss.item(); n += 1; step += 1
        r = evaluate(ema.m, hold_val, tta=False, thrs=(0.5,), buildings=True)
        px_ = r["pixel"][0.5]
        rec = dict(epoch=ep, step=step, loss=run / max(n, 1), xview2=px_["xview2_score"], loc_f1=px_["loc_f1"],
                   dmg_f1=px_["dmg_f1_harmonic"], bld_macro_f1=r["building"]["macro_f1"],
                   minutes=(time.time() - t0) / 60)
        hist.append(rec)
        flag = ""
        if rec["xview2"] > best:
            best = rec["xview2"]; torch.save(ema.m.state_dict(), Path(CFG["OUT"]) / "best_ema.pt"); flag = "  <- best"
        print(f"ep {ep:2d} loss {rec['loss']:.4f} | xview2 {rec['xview2']:.4f} locF1 {rec['loc_f1']:.3f} "
              f"dmgF1 {rec['dmg_f1']:.3f} | building macro-F1 {rec['bld_macro_f1']:.3f} | {rec['minutes']:.1f} min{flag}")
        json.dump(hist, open(Path(CFG["OUT"]) / "train_log.json", "w"), indent=1)
        if (time.time() - t0) / 3600 > CFG["TIME_BUDGET_H"]:
            print("time budget reached"); break
    return hist


if ARGS.skip_train:
    history = json.load(open(Path(CFG["OUT"]) / "train_log.json"))
else:
    history = run_training()

# %%
h = history
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].plot([r["epoch"] for r in h], [r["loss"] for r in h], marker="o"); ax[0].set_title("training loss")
ax[1].plot([r["epoch"] for r in h], [r["xview2"] for r in h], marker="o", label="xView2-style")
ax[1].plot([r["epoch"] for r in h], [r["loc_f1"] for r in h], marker="o", label="localization F1")
ax[1].plot([r["epoch"] for r in h], [r["dmg_f1"] for r in h], marker="o", label="damage F1 (harmonic)"); ax[1].legend(); ax[1].set_title("hold subset, pixel level")
ax[2].plot([r["epoch"] for r in h], [r["bld_macro_f1"] for r in h], marker="o", color="C3"); ax[2].set_title("hold subset, building macro-F1")
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(Path(CFG["OUT"]) / "curves.png", dpi=130); plt.show()

# %% [markdown]
# ## 8. Final evaluation
#
# 1. Load the best EMA weights.
# 2. **Hold** (all images, 8-fold TTA): pick the building threshold. Nothing else is tuned on hold except the checkpoint.
# 3. **Test**, read once, with that threshold.

# %%
net = SiameseUNet(CFG["ENCODER"], pretrained=False).to(DEV)
net.load_state_dict(torch.load(Path(CFG["OUT"]) / "best_ema.pt", map_location=DEV))
net.eval()

t0 = time.time()
hold_res = evaluate(net, by_split["hold"], tta=True, thrs=CFG["THRS"], buildings=False)
scores = {t: hold_res["pixel"][t]["xview2_score"] for t in CFG["THRS"]}
THR = max(scores, key=scores.get)
print("hold xView2-style score by threshold:", {t: round(s, 4) for t, s in scores.items()}, "-> thr", THR,
      f"({(time.time()-t0)/60:.1f} min)")

# %%
t0 = time.time()
test_res = evaluate(net, by_split["test"], tta=True, thrs=(THR,), buildings=True)
px_ = test_res["pixel"][THR]; bd = test_res["building"]
print(f"TEST  (thr {THR}, 8-fold TTA, {(time.time()-t0)/60:.1f} min)")
print(f"  pixel : localization F1 {px_['loc_f1']:.4f} | damage F1 (harmonic) {px_['dmg_f1_harmonic']:.4f} | xView2-style {px_['xview2_score']:.4f}")
print("  pixel F1 per class:", {k: round(v, 3) for k, v in px_["f1"].items()})
print(f"  building level ({bd['n']} buildings, GT footprints): macro-F1 {bd['macro_f1']:.4f} | accuracy {bd['accuracy']:.4f}")
print("  building F1 per class:", dict(zip(CLASS_NAMES[1:], np.round(bd["f1"], 3))))

# %% [markdown]
# ### Building-level confusion matrix and per-event scores

# %%
cm = bd["cm"]; cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a, M, t, fmt in [(ax[0], cm, "counts", "d"), (ax[1], cmn, "row-normalised (recall)", ".2f")]:
    im = a.imshow(M, cmap="Blues")
    a.set_xticks(range(4)); a.set_yticks(range(4)); a.set_xticklabels(CLASS_NAMES[1:], rotation=30); a.set_yticklabels(CLASS_NAMES[1:])
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(f"building-level confusion, {t}")
    for i in range(4):
        for j in range(4):
            a.text(j, i, format(M[i, j], fmt), ha="center", va="center", color="white" if M[i, j] > M.max() * .55 else "black")
plt.tight_layout(); plt.savefig(Path(CFG["OUT"]) / "confusion_building.png", dpi=130); plt.show()

print(f"{'event':32s} {'n':>7s} {'macro-F1':>9s} {'acc':>7s}")
for e, r in test_res["per_event"].items():
    print(f"{e:32s} {r['n']:7d} {r['macro_f1']:9.3f} {r['accuracy']:7.3f}")

# %% [markdown]
# ### Qualitative results
#
# Rows show **before / after / ground truth / prediction**. Pick a few good *and* a few bad cases for the report: the
# failures (missed small buildings, minor vs major confusion, shadows, clouds) are what the error analysis needs.

# %%
def show_predictions(items, n=6, seed=0, worst=False):
    rr = random.Random(seed); pick = [it for it in items if len(it["buildings"]) > 25]
    pick = rr.sample(pick, min(n, len(pick)))
    ds = XBDFull(pick)
    fig, ax = plt.subplots(len(pick), 4, figsize=(15, 3.7 * len(pick)))
    ax = np.atleast_2d(ax)
    for r, (pre, post, mask, _) in enumerate(ds):
        with torch.no_grad():
            seg, loc = predict_probs(net, pre[None].to(DEV), post[None].to(DEV), tta=False)
            pred = combine(seg, loc, THR)[0].cpu().numpy().astype(np.uint8)
        un = lambda t: np.clip((t.numpy().transpose(1, 2, 0) * STD + MEAN) * 255, 0, 255).astype(np.uint8)
        m = mask.numpy().astype(np.uint8)
        for a, im, t in zip(ax[r], [un(pre), un(post), colorize(m), colorize(pred)], ["before", "after", "ground truth", "prediction"]):
            a.imshow(im); a.set_title(f"{pick[r]['stem']}  {t}" if t == "before" else t, fontsize=8); a.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=PALETTE[i] / 255, label=CLASS_NAMES[i]) for i in range(1, 5)], loc="lower center", ncol=4)
    plt.tight_layout(rect=(0, 0.02, 1, 1)); plt.savefig(Path(CFG["OUT"]) / f"qualitative_{seed}.png", dpi=110); plt.show()


show_predictions(by_split["test"], n=5, seed=1)

# %% [markdown]
# ## 9. Save results (push the JSON and PNG files to `results/unet/` in the repository)

# %%
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


summary = dict(config=CFG, threshold=THR, hold_pixel_by_threshold=hold_res["pixel"],
               test=dict(pixel=px_, building=bd, per_event=test_res["per_event"]), n_params_M=n_par,
               history=history)
json.dump(jsonable(summary), open(Path(CFG["OUT"]) / "unet_results.json", "w"), indent=1)
print("saved:", sorted(os.listdir(CFG["OUT"])))

# %% [markdown]
# ## 10. What to write in the report
#
# * **Why segmentation here:** the classifier assumes the building outlines are known; a real response team gets raw
#   imagery. This module removes that assumption.
# * **Compare honestly with the classifier:** report the building-level macro-F1 next to the crop classifier's, and say
#   that the footprints are the *ground-truth* ones (so it measures damage recognition, not localization), and that the
#   black-crop filter is not applied here.
# * **Ablations worth one table each (if time allows):** no change fusion (`b` only), no full-resolution skip, no focus
#   sampling (`P_FOCUS=0`), no EMA, no TTA. Change one `CFG` entry, shorten `EPOCHS`, rerun.
# * **Error analysis:** small buildings (< 20 px), minor/major confusion, per-event scores above, missed buildings
#   (localization recall) versus mislabeled ones.
# * **Limitations:** one seed, official split where all events appear in every split (probably optimistic, see protocol B
#   of the classifier), pixel score is an approximation of the official xView2 scorer.

# %% [markdown]
# ## 11. Class imbalance: undo the over-correction (post-hoc prior correction, no retraining)
#
# **What the confusion matrix of the first run shows.** The rare classes are *over*-predicted: precision is lower than
# recall for minor (0.58 vs 0.74), major (0.77 vs 0.73) and destroyed (0.76 vs 0.89), while no-damage has precision 0.98 and
# recall 0.93. Of the true no-damage buildings, 1,825 were called *minor*. Class weights and focus sampling made the
# training distribution much more balanced than the real one (75% of the buildings are no-damage), so the model's
# probabilities are shifted towards the damaged classes. This is a classic **prior shift**.
#
# **Fix.** Multiply the four class probabilities by per-class factors `w` before the arg-max (`w[no-damage] = 1`).
# `w` is tuned on `hold` only (3 free parameters, 54k buildings) to maximise the building-level macro-F1, then applied
# once to `test`. The network is not touched, so this costs about 12 min per pass instead of 2 h of training.
#
# Run this section after the model is available (`net`), either in the same session or after running the setup cells
# (sections 0-6) in a new one, with `best_ema.pt` in `CFG["OUT"]`. Sections 7 and 8 can be skipped.

# %%
if "net" not in globals():
    net = SiameseUNet(CFG["ENCODER"], pretrained=False).to(DEV)
    net.load_state_dict(torch.load(Path(CFG["OUT"]) / "best_ema.pt", map_location=DEV))
net.eval()
THR = globals().get("THR", 0.5)
RUN_PIXEL_EVAL = True          # one more 12 min pass on test to also get the pixel-level scores with the new weights

# class factors used by the earlier functions (they read these globals at call time)
WB = np.ones(4, np.float32); WT = torch.ones(1, 4, 1, 1, device=DEV)


def set_class_weights(w):
    global WB, WT
    WB = np.asarray(w, np.float32); WT = torch.tensor(WB, device=DEV).view(1, 4, 1, 1)


def combine(seg, loc, thr):
    dmg = (seg[:, 1:] * WT).argmax(1) + 1
    return torch.where(loc[:, 0] > thr, dmg, torch.zeros_like(dmg))


def building_mean_probs(prob_dmg, buildings, drop_border=True):
    # mean P(class 1..4) inside each ground-truth footprint -> ((n,4) array, [labels])
    _, H, W = prob_dmg.shape
    means, ys = [], []
    for coords, lab in buildings:
        if lab == 255:
            continue
        c = np.round(coords).astype(np.int32)
        x0, y0 = c.min(0); x1, y1 = c.max(0) + 1
        if drop_border and (x0 <= 0 or y0 <= 0 or x1 >= W or y1 >= H):
            continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [c - np.array([x0, y0], np.int32)], 1)
        sel = m.astype(bool)
        if not sel.any():
            continue
        means.append(prob_dmg[:, y0:y1, x0:x1][:, sel].astype(np.float32).mean(1)); ys.append(lab)
    return np.array(means, np.float32).reshape(-1, 4), ys


def building_predictions(prob_dmg, buildings, drop_border=True):
    mp, ys = building_mean_probs(prob_dmg, buildings, drop_border)
    return ys, ((mp * WB).argmax(1) + 1).tolist()


@torch.no_grad()
def collect_building_probs(net, items, tta=True):
    dl = DataLoader(XBDFull(items), batch_size=2, num_workers=CFG["WORKERS"], shuffle=False)
    P, Y, E = [], [], []
    for pre, post, mask, idx in dl:
        seg, _ = predict_probs(net, pre.to(DEV), post.to(DEV), tta)
        pd_ = seg[:, 1:].cpu().numpy()
        for b, i in enumerate(idx.tolist()):
            m_, y_ = building_mean_probs(pd_[b], items[i]["buildings"])
            P.append(m_); Y += y_; E += [items[i]["event"]] * len(y_)
    return np.concatenate(P).astype(np.float64), np.array(Y), np.array(E)


def prf(y, pred):
    cm = np.bincount((y - 1) * 4 + (pred - 1), minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return cm, prec, rec, f1


def tune_weights(P, y, grid=np.exp(np.linspace(-1.5, 1.5, 31)), rounds=4):
    # coordinate ascent on the 3 factors of the damaged classes, objective = building macro-F1
    score = lambda w: prf(y, (P * w).argmax(1) + 1)[3].mean()
    w = np.ones(4); best = score(w)
    for _ in range(rounds):
        for c in (1, 2, 3):
            cand = []
            for g in grid:
                w2 = w.copy(); w2[c] = g; cand.append((score(w2), g))
            sc, g = max(cand)
            if sc > best + 1e-6:
                best, w[c] = sc, g
    return w, best


t0 = time.time()
P_h, y_h, E_h = collect_building_probs(net, by_split["hold"])
print(f"hold: {len(y_h)} buildings collected in {(time.time()-t0)/60:.1f} min")
w_star, f_h = tune_weights(P_h, y_h)
print("tuned class factors [no-damage, minor, major, destroyed]:", np.round(w_star, 3))
print(f"hold building macro-F1: {prf(y_h, P_h.argmax(1) + 1)[3].mean():.4f} -> {f_h:.4f}  (tuned on hold, so optimistic)")

# %%
t0 = time.time()
P_t, y_t, E_t = collect_building_probs(net, by_split["test"])
print(f"test: {len(y_t)} buildings collected in {(time.time()-t0)/60:.1f} min")
pred0, pred1 = P_t.argmax(1) + 1, (P_t * w_star).argmax(1) + 1
cm0, p0, r0, f0 = prf(y_t, pred0); cm1, p1, r1, f1_ = prf(y_t, pred1)

print(f"\nTEST building level (weights tuned on hold only)")
print(f"{'':12s} {'prec':>12s} {'recall':>12s} {'F1':>12s}      (before -> after)")
for k, n in enumerate(CLASS_NAMES[1:]):
    print(f"{n:12s} {p0[k]:.3f}->{p1[k]:.3f}  {r0[k]:.3f}->{r1[k]:.3f}  {f0[k]:.3f}->{f1_[k]:.3f}")
print(f"{'macro-F1':12s} {'':12s} {'':12s} {f0.mean():.4f}->{f1_.mean():.4f}")
print(f"{'accuracy':12s} {'':12s} {'':12s} {np.diag(cm0).sum()/cm0.sum():.4f}->{np.diag(cm1).sum()/cm1.sum():.4f}")

print(f"\n{'event':24s} {'n':>6s} {'acc before':>11s} {'acc after':>10s}")
for e in sorted(set(E_t)):
    s_ = E_t == e
    print(f"{e:24s} {s_.sum():6d} {np.mean(pred0[s_] == y_t[s_]):11.3f} {np.mean(pred1[s_] == y_t[s_]):10.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a, cm_, t in [(ax[0], cm0, "before"), (ax[1], cm1, "after prior correction")]:
    M = cm_ / np.maximum(cm_.sum(1, keepdims=True), 1)
    a.imshow(M, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(4)); a.set_yticks(range(4)); a.set_xticklabels(CLASS_NAMES[1:], rotation=30); a.set_yticklabels(CLASS_NAMES[1:])
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(f"building-level recall matrix, {t}")
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] > .55 else "black")
plt.tight_layout(); plt.savefig(Path(CFG["OUT"]) / "confusion_building_calibrated.png", dpi=130); plt.show()

# %%
cal = dict(weights=w_star.tolist(), threshold=THR,
           test_building=dict(before=dict(macro_f1=float(f0.mean()), f1=f0.tolist(), precision=p0.tolist(), recall=r0.tolist()),
                              after=dict(macro_f1=float(f1_.mean()), f1=f1_.tolist(), precision=p1.tolist(), recall=r1.tolist())))
if RUN_PIXEL_EVAL:
    set_class_weights(w_star)
    t0 = time.time()
    r_new = evaluate(net, by_split["test"], tta=True, thrs=(THR,), buildings=False)
    set_class_weights(np.ones(4))
    pn = r_new["pixel"][THR]
    cal["test_pixel_after"] = pn
    print(f"TEST pixel level with the new factors ({(time.time()-t0)/60:.1f} min): localization F1 {pn['loc_f1']:.4f} | "
          f"damage F1 (harmonic) {pn['dmg_f1_harmonic']:.4f} | xView2-style {pn['xview2_score']:.4f}")
    print("  pixel F1 per class:", {k: round(v, 3) for k, v in pn["f1"].items()})
    if "px_" in globals():
        print(f"  (before: xView2-style {px_['xview2_score']:.4f}, damage F1 {px_['dmg_f1_harmonic']:.4f})")
json.dump(jsonable(cal) if "jsonable" in globals() else cal, open(Path(CFG["OUT"]) / "calibration_results.json", "w"), indent=1)

# %% [markdown]
# ### If the correction is not enough: retrain with softer rebalancing (optional ablation, ~2 h)
#
# The first run used `CW_POWER=0.5`, `FOCUS_POWER=0.75`, `P_FOCUS=0.7`. If section 11 shows that the factors are far from 1
# (for example minor below 0.6), the training distribution was too far from the real one. Run a second training with
# `CW_POWER=0.25`, `FOCUS_POWER=0.5`, `P_FOCUS=0.5` and `CFG["OUT"]="/kaggle/working/unet_soft"` (so `best_ema.pt` is not
# overwritten), then apply section 11 to it as well. Report both rows in one table: *hard rebalancing*, *hard + prior
# correction*, *soft rebalancing*, *soft + prior correction*. That is a clean imbalance study for the report.
