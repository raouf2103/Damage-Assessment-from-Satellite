#!/usr/bin/env python
"""
train_full_ema_color.py - train_full_v3.py + three optional improvements (EMA, shared colour augmentation, weight saving).
(Earlier runs of this script were done under the name train_full_v4.py; the code is identical.)
Put this file in scripts/ next to train_full_v3.py (it imports it; nothing of the team's code is modified).

With the default options (--ema 0 --color 0) it behaves exactly like train_full_v3.py, so a run with the
options ON can be compared with a run with them OFF (same --seed, same folds) = a clean ablation.

New options (all other options are those of train_full_v3.py, see its --help)
  --ema D           exponential moving average of the weights, decay D (e.g. 0.999). The EMA model is the one
                    evaluated. Usually a little better and less noisy than the last step.
  --color S         photometric augmentation shared by the before and after crop of a building: per-channel gain,
                    gamma and brightness drawn in +-S (e.g. 0.25). Goal: robustness to the sun / sensor / season
                    changes between disasters (protocol B). Shared, so the before/after difference that carries
                    the damage signal is not destroyed. 0 = off.
  --save-weights    save the fp16 weights of every trained model in <out>/weights/ (the README says weights are
                    not stored, so Grad-CAM or retrieval with fine-tuned features needs a retrain). Never commit them.
  --target loeo     run train_loeo.py (protocol B, held-out hurricane) with the same improvements, instead of
                    train_full_v3.py.

Fixes
  * if --old-pred has a different length from the test set (e.g. your cache has 51,597 test crops, the shared
    one 14,863), the paired bootstrap is skipped instead of crashing after hours of training.

Examples (repo root)
  # control: same as v3, another seed
  python scripts/train_full_ema_color.py --index data/index.csv --cache cache --search results/search \
      --ids c6dfc61b --out /kaggle/working/ctrl --tag ctrl_s1 --seed 1 --folds 0 --hours 3
  # improved
  python scripts/train_full_ema_color.py --index data/index.csv --cache cache --search results/search \
      --ids c6dfc61b --out /kaggle/working/imp --tag imp_s1 --seed 1 --folds 0 --hours 3 \
      --ema 0.999 --color 0.25 --save-weights
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import train_full_v3 as tf  # noqa: E402

CFG = {"ema": 0.0, "color": 0.0, "save_weights": False}
_COUNTER = [0]


# ----------------------------------------------------------------------------- helpers
def color_aug(a, b, s):
    """a, b: uint8 tensors (B, H, W, 3). The SAME random gain/gamma/brightness is applied to the before and the
    after crop of each building (the shift between two events is common to the whole scene)."""
    n = a.shape[0]
    gain = 1.0 + (torch.rand(n, 1, 1, 3) * 2 - 1) * s
    gamma = torch.exp((torch.rand(n, 1, 1, 1) * 2 - 1) * s)
    bias = (torch.rand(n, 1, 1, 1) * 2 - 1) * 0.5 * s
    out = []
    for x in (a, b):
        x = (x.float() / 255.0).clamp_(1e-4, 1.0) ** gamma
        x = (x * gain + bias).clamp_(0.0, 1.0)
        out.append((x * 255.0).round().to(torch.uint8))
    return out[0], out[1]


@torch.no_grad()
def ema_update(ema, model, d):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(d).add_(p.detach(), alpha=1.0 - d)
    for be, bb in zip(ema.buffers(), model.buffers()):
        be.copy_(bb)


def save_weights(model, cfg, args):
    d = f"{args.out}/weights"
    os.makedirs(d, exist_ok=True)
    path = f"{d}/{args.tag}_{cfg['fam']}_s{cfg['size']}_{_COUNTER[0]}.pt"
    _COUNTER[0] += 1
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save(sd, path)
    print(f"    weights saved: {path}", flush=True)


# ----------------------------------------------------------------------------- fit (same as train_full_v3.fit + options)
def fit_v4(cfg, P, Q, rows, y, steps, alpha, args, dev):
    torch.manual_seed(args.seed)
    model = tf.build_model(cfg, dev)
    mean, std = tf.norm_of(model, dev)
    ema = None
    if CFG["ema"] > 0:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    bb = list(model.bb.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr_bb"]}, {"params": other, "lr": cfg["lr_head"]}],
                            weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    warm = max(50, int(0.08 * steps))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    cnt = np.bincount(y, minlength=4).astype(float)
    w = cnt[y] ** -alpha
    w /= w.sum()
    rng = np.random.default_rng(args.seed)
    t0, run = time.time(), 0.0
    model.train()
    for step in range(steps):
        pick = rng.choice(len(y), args.bs, p=w)
        mult = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, steps - warm)))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * mult
        idx = torch.from_numpy(rows[pick])
        ra, rb = P[idx], Q[idx]
        if CFG["color"] > 0:
            ra, rb = color_aug(ra, rb, CFG["color"])
        a, b = tf.prep(ra, rb, cfg["size"], mean, std, dev, train=True)
        yy = torch.from_numpy(y[pick]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            c, o = model(a, b)
        loss = tf.loss_fn(c, o, yy, cfg["smoothing"], cfg["lam"], None)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema_update(ema, model, min(CFG["ema"], (1.0 + step) / (10.0 + step)))
        run += loss.item()
        if (step + 1) % 500 == 0:
            print(f"    step {step + 1}/{steps} loss {run / 500:.4f} ({time.time() - t0:.0f}s)", flush=True)
            run = 0.0
    final = ema if ema is not None else model
    if CFG["save_weights"]:
        save_weights(final, cfg, args)
    return final, mean, std, time.time() - t0


_orig_evaluate = tf.evaluate


def evaluate_safe(args, y, groups_te, yte, evte, done):
    if args.old_pred and os.path.exists(args.old_pred):
        n_old = np.load(args.old_pred).shape[0]
        if n_old != len(yte):
            print(f"\n(--old-pred has {n_old} rows but the test set has {len(yte)}: paired bootstrap skipped)", flush=True)
            args.old_pred = None
    return _orig_evaluate(args, y, groups_te, yte, evte, done)


# ----------------------------------------------------------------------------- entry point
def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--target", default="full", choices=["full", "loeo"])
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--color", type=float, default=0.0)
    ap.add_argument("--save-weights", action="store_true")
    ext, rest = ap.parse_known_args()
    CFG.update(ema=ext.ema, color=ext.color, save_weights=ext.save_weights)
    print(f"train_full_ema_color options: {CFG} | target {ext.target}", flush=True)
    sys.argv = [sys.argv[0]] + rest
    tf.fit = fit_v4
    tf.evaluate = evaluate_safe
    if ext.target == "loeo":
        import train_loeo
        train_loeo.main()
    else:
        tf.main()


if __name__ == "__main__":
    main()
