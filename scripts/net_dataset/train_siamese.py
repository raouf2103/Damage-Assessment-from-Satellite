#!/usr/bin/env python
"""Entraîne le siamois ViT (DINO ViT-S/16) sur le cache de vignettes xBD, une graine après l'autre.

Exemple :
    python scripts/train_siamese.py --cache-dir /kaggle/input/.../xbd_cache --out-dir outputs --seeds 42 1337 2024
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from xbd.data import find_group_key, load_crops, make_validation_split
from xbd.train import FinetuneConfig, predict_logits, train_siamese
from xbd.utils import env_info, jsonable, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, help="dossier contenant train_bal/ et test/")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2024])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = load_crops(os.path.join(args.cache_dir, "train_bal"))
    test = load_crops(os.path.join(args.cache_dir, "test"))
    key = find_group_key(train.meta)
    idx_fit, idx_val = make_validation_split(train.y, train.meta[key] if key else None, args.val_fraction, 42)
    os.makedirs(args.out_dir, exist_ok=True)

    report = {"env": env_info(), "args": vars(args), "seeds": {}}
    for seed in args.seeds:
        cfg = FinetuneConfig(seed=seed, epochs=args.epochs, batch_size=args.batch_size)
        model, hist, ckpt = train_siamese(train.pre, train.post, train.y, idx_fit, idx_val, cfg, device, args.out_dir)
        test_logits = predict_logits(model, test.pre, test.post, np.arange(len(test)), cfg, device, tta=True)
        val_logits = predict_logits(model, train.pre, train.post, idx_val, cfg, device, tta=True)
        np.savez(os.path.join(args.out_dir, f"logits_seed{seed}.npz"), val=val_logits, test=test_logits)
        report["seeds"][seed] = {"history": hist, "checkpoint": ckpt, "config": cfg}
        set_seed(seed)
    with open(os.path.join(args.out_dir, "train_report.json"), "w") as f:
        json.dump(jsonable(report), f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
