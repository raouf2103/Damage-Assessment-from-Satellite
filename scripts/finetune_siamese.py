#!/usr/bin/env python
"""
Siamese end-to-end fine-tuning for xBD damage classification (pre/post building crops).

Reads the SAME cache as extract_embeddings.py:
    {cache}/{split}/meta.csv + shard_XXXX.npz (keys "pre", "post", 5000 crops per shard)

Design
  * shared backbone (timm) encodes pre and post -> head on [f_pre, f_post, f_post - f_pre]
  * loss = CE (label smoothing) + lambda * ordinal BCE  (no < minor < major < destroyed)
  * same dihedral augmentation applied to pre and post, independent mild photometric jitter
  * GroupKFold by image id -> out-of-fold probabilities for stacking, + test probabilities (8x dihedral TTA)
  * the LAST epoch is used: nothing is selected on the test set

Examples (Kaggle)
  # one fold of a 5-fold CV (run folds 0..4 in separate sessions/cells to get full OOF)
  python scripts/finetune_siamese.py --cache $CACHE --out /kaggle/working/ft_convnext \
      --arch convnext_tiny.fb_in22k_ft_in1k --size 128 --epochs 12 --folds 5 --run-folds 0

  # train on all of train_bal, predict test only
  python scripts/finetune_siamese.py --cache $CACHE --out /kaggle/working/ft_full --folds 1
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

SHARD = 5000
HOLD = np.array([37971, 6338, 4605, 4223], float)  # official hold class counts (prior only, no test labels)
NAMES = ["no-damage", "minor", "major", "destroyed"]


# ----------------------------------------------------------------------------- data
def label_of(s):
    s = str(s).lower()
    if "minor" in s:
        return 1
    if "major" in s:
        return 2
    if "destroy" in s:
        return 3
    if s.startswith("no"):
        return 0
    return -1  # un-classified


def load_split(cache, split, black_thr=0.05):
    meta = pd.read_csv(f"{cache}/{split}/meta.csv")
    keep = ~((meta.black_pre > black_thr) | (meta.black_post > black_thr)).values
    y_all = np.array([label_of(s) for s in meta.subtype])
    keep &= y_all >= 0
    files = sorted(glob.glob(f"{cache}/{split}/shard_*.npz"))
    pre, post = [], []
    for f in files:
        z = np.load(f)
        pre.append(z["pre"])
        post.append(z["post"])
    pre, post = np.concatenate(pre), np.concatenate(post)
    assert len(pre) == len(meta), f"{split}: {len(pre)} crops vs {len(meta)} meta rows"
    meta = meta[keep].reset_index(drop=True)
    group = meta["image"].astype(str).values if "image" in meta.columns else (np.arange(len(meta)) // 20).astype(str)
    event = meta["event"].astype(str).values if "event" in meta.columns else np.zeros(len(meta), str)
    return (torch.from_numpy(pre[keep]), torch.from_numpy(post[keep]),
            y_all[keep].astype(np.int64), group, event)


def dihedral(x, t):
    """x: (B,C,H,W); t in 0..7 -> rot90 * (t % 4), then horizontal flip if t >= 4."""
    x = torch.rot90(x, t % 4, dims=(2, 3))
    return x.flip(3) if t >= 4 else x


def to_float(x_u8, dev):
    return x_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


def prep(pre_u8, post_u8, size, mean, std, dev, train, tta=None):
    a, b = to_float(pre_u8, dev), to_float(post_u8, dev)
    B = a.shape[0]
    if train:
        t = torch.randint(0, 8, (B,))
        for k in range(8):  # same geometric transform for pre and post of a sample
            m = (t == k).nonzero(as_tuple=True)[0]
            if len(m):
                a[m] = dihedral(a[m], k)
                b[m] = dihedral(b[m], k)
        for x in (a, b):  # independent mild brightness / contrast jitter
            br = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
            ct = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            x.copy_(((x - mu) * ct + mu) * br)
    elif tta is not None:
        a, b = dihedral(a, tta), dihedral(b, tta)
    out = []
    for x in (a, b):
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp_(0, 1)
        out.append((x - mean) / std)
    return out


# ----------------------------------------------------------------------------- model
class Siamese(nn.Module):
    def __init__(self, arch, size, pretrained, drop):
        super().__init__()
        kw = {"img_size": size} if any(s in arch for s in ("vit", "deit", "dinov2", "eva", "swin")) else {}
        self.bb = timm.create_model(arch, pretrained=pretrained, num_classes=0, **kw)
        d = self.bb.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(3 * d), nn.Dropout(drop),
            nn.Linear(3 * d, 512), nn.GELU(), nn.Dropout(drop),
            nn.Linear(512, 4 + 3),  # 4 class logits + 3 ordinal logits (y>0, y>1, y>2)
        )

    def forward(self, pre, post):
        B = pre.shape[0]
        f = self.bb(torch.cat([pre, post]))
        a, b = f[:B], f[B:]
        o = self.head(torch.cat([a, b, b - a], 1))
        return o[:, :4], o[:, 4:]


def probs_from(cls_logit, ord_logit):
    p_cls = cls_logit.float().softmax(1)
    g = ord_logit.float().sigmoid()  # P(y > k)
    g = torch.cummin(g, dim=1).values  # enforce monotonicity
    p_ord = torch.stack([1 - g[:, 0], g[:, 0] - g[:, 1], g[:, 1] - g[:, 2], g[:, 2]], 1).clamp_(1e-6, 1)
    p_ord = p_ord / p_ord.sum(1, keepdim=True)
    return 0.5 * (p_cls + p_ord)


def loss_fn(cls_logit, ord_logit, y, smoothing, lam, class_w):
    ce = F.cross_entropy(cls_logit.float(), y, weight=class_w, label_smoothing=smoothing)
    tgt = (y[:, None] > torch.arange(3, device=y.device)[None]).float()
    bce = F.binary_cross_entropy_with_logits(ord_logit.float(), tgt)
    return ce + lam * bce


@torch.no_grad()
def predict(model, pre, post, size, mean, std, dev, bs, tta_n):
    model.eval()
    P = np.zeros((len(pre), 4), np.float32)
    for i in range(0, len(pre), bs):
        acc = 0
        for t in range(tta_n):
            a, b = prep(pre[i:i + bs], post[i:i + bs], size, mean, std, dev, train=False, tta=t)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                c, o = model(a, b)
            acc = acc + probs_from(c, o)
        P[i:i + bs] = (acc / tta_n).cpu().numpy()
    return P


def report(tag, y, P, event, prior_corr=None):
    pred = P.argmax(1)
    r = {"macro_f1": float(f1_score(y, pred, average="macro")),
         "per_class_f1": f1_score(y, pred, average=None, labels=range(4)).round(4).tolist(),
         "confusion": confusion_matrix(y, pred, labels=range(4)).tolist()}
    if prior_corr is not None:
        pc = (P * prior_corr).argmax(1)
        r["macro_f1_prior_corrected"] = float(f1_score(y, pc, average="macro"))
        r["per_class_f1_prior_corrected"] = f1_score(y, pc, average=None, labels=range(4)).round(4).tolist()
    print(f"[{tag}] macro-F1 {r['macro_f1']:.4f}"
          + (f" | prior-corrected {r['macro_f1_prior_corrected']:.4f}" if prior_corr is not None else "")
          + f" | per-class {r['per_class_f1']}", flush=True)
    return r


# ----------------------------------------------------------------------------- train
def train_one(args, dev, Xtr_pre, Xtr_post, ytr, val=None):
    model = Siamese(args.arch, args.size, not args.no_pretrained, args.drop).to(dev)
    cfg = model.bb.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=dev).view(1, 3, 1, 1)

    opt = torch.optim.AdamW([
        {"params": model.bb.parameters(), "lr": args.lr_bb},
        {"params": model.head.parameters(), "lr": args.lr_head},
    ], weight_decay=args.wd)
    base = [g["lr"] for g in opt.param_groups]
    n = len(ytr)
    steps_per_epoch = n // args.bs
    total, warm = steps_per_epoch * args.epochs, steps_per_epoch  # 1 epoch warmup
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")

    # optional class-balanced sampling (train_bal is already roughly balanced)
    if args.sampler:
        cnt = np.bincount(ytr, minlength=4).astype(float)
        w = (1.0 / cnt)[ytr]
        w = torch.from_numpy(w / w.sum())
    class_w = None
    if args.class_weights:
        cnt = np.bincount(ytr, minlength=4).astype(float)
        class_w = torch.tensor(cnt.sum() / (4 * cnt), dtype=torch.float32, device=dev)

    step = 0
    for ep in range(args.epochs):
        model.train()
        order = (torch.multinomial(w, n, replacement=True).numpy() if args.sampler
                 else np.random.permutation(n))
        t0, run = time.time(), 0.0
        for i in range(steps_per_epoch):
            idx = torch.from_numpy(order[i * args.bs:(i + 1) * args.bs])
            lr_mult = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * lr_mult
            a, b = prep(Xtr_pre[idx], Xtr_post[idx], args.size, mean, std, dev, train=True)
            y = torch.from_numpy(ytr[idx.numpy()]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                c, o = model(a, b)
            loss = loss_fn(c, o, y, args.smoothing, args.lam, class_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            step += 1
        msg = f"epoch {ep + 1}/{args.epochs} loss {run / steps_per_epoch:.4f} ({time.time() - t0:.0f}s)"
        if val is not None and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            Pv = predict(model, val[0], val[1], args.size, mean, std, dev, args.bs * 2, 1)
            msg += f" | val macro-F1 {f1_score(val[2], Pv.argmax(1), average='macro'):.4f}"
        print(msg, flush=True)
    return model, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", default="train_bal")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--arch", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr-bb", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the ordinal BCE term")
    ap.add_argument("--sampler", action="store_true", help="class-balanced sampling")
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--folds", type=int, default=5, help="GroupKFold by image; <=1 = train on all, no OOF")
    ap.add_argument("--run-folds", type=int, nargs="*", default=[0])
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--tta", type=int, default=8, choices=[1, 2, 4, 8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    tag = args.arch.split(".")[0] + f"_s{args.size}_seed{args.seed}"

    print("loading caches ...", flush=True)
    tr_pre, tr_post, ytr, gtr, _ = load_split(args.cache, args.train_split)
    te_pre, te_post, yte, _, evte = load_split(args.cache, args.test_split)
    print(f"train {len(ytr)} | test {len(yte)} | train class counts {np.bincount(ytr, minlength=4).tolist()}")
    prior = HOLD / HOLD.sum()
    train_prior = np.bincount(ytr, minlength=4) / len(ytr)
    prior_corr = (prior / train_prior).astype(np.float32)

    if args.folds <= 1:
        splits = [(None, np.arange(len(ytr)), None)]
    else:
        gkf = GroupKFold(args.folds)
        all_splits = list(gkf.split(np.zeros(len(ytr)), ytr, gtr))
        splits = [(f, *all_splits[f]) for f in args.run_folds]

    for f, tr_idx, va_idx in splits:
        name = f"{tag}_fold{f}" if f is not None else f"{tag}_full"
        print(f"\n=== {name}: train {len(tr_idx)}" + (f" | val {len(va_idx)}" if va_idx is not None else ""), flush=True)
        val = (tr_pre[va_idx], tr_post[va_idx], ytr[va_idx]) if va_idx is not None else None
        model, mean, std = train_one(args, dev, tr_pre[tr_idx], tr_post[tr_idx], ytr[tr_idx], val)

        res = {"args": vars(args)}
        if va_idx is not None:
            Pv = predict(model, val[0], val[1], args.size, mean, std, dev, args.bs * 2, args.tta)
            res["val"] = report("val/OOF", val[2], Pv, None)
            np.savez_compressed(f"{args.out}/{name}_oof.npz", idx=va_idx, proba=Pv, y=val[2])
        Pt = predict(model, te_pre, te_post, args.size, mean, std, dev, args.bs * 2, args.tta)
        res["test"] = report("test (last epoch, monitoring only)", yte, Pt, evte, prior_corr)
        res["test_per_event_macro_f1"] = {
            e: float(f1_score(yte[evte == e], (Pt * prior_corr).argmax(1)[evte == e], average="macro"))
            for e in np.unique(evte) if (evte == e).sum() > 50}
        np.savez_compressed(f"{args.out}/{name}_test.npz", proba=Pt, y=yte)
        json.dump(res, open(f"{args.out}/{name}.json", "w"), indent=2)
        torch.save(model.state_dict(), f"{args.out}/{name}.pt")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
