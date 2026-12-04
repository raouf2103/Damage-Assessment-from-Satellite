#!/usr/bin/env python
"""
autosearch.py - time-budgeted, resumable architecture + hyper-parameter search for xBD damage
classification, followed by 5-fold OOF training of the best diverse models and a stacked ensemble.

Needs scripts/finetune_siamese.py (same folder) for the data loader, augmentation, losses and TTA.

Stages (cumulative wall-clock budget split with --split, default 20% / 30% / 50%)
  1  SCREEN : many random configs across model families, short schedule (--e1 epochs) on a
              fraction of fold-0 train (--s1-frac), scored on the full fold-0 val (out-of-fold)
  2  REFINE : top configs (max 2 per family) retrained with the full schedule (--e2) on fold 0,
              saving val/test probabilities
  3  FINAL  : best-per-family finalists trained on folds 1..4 (fold 0 reused) -> full OOF + test
              probabilities; model-major order so a model is either complete or dropped
  stack     : mean ensemble, logistic-regression stack on OOF log-probs, prior correction and
              per-class offsets tuned on OOF only, applied ONCE to test

Everything is resumable: every finished run writes out/runs/<id>.json (+ probabilities for stages
2/3), and is skipped on restart. If you restart, pass --hours = the time you still want to use.
Model families: siamese timm backbones (ConvNeXt-T/S, DINOv2 ViT-S/B, EfficientNet-B3, ResNet50)
and "fpn" models = a U-Net/FPN-style multi-scale change decoder on top of a CNN backbone.
Test labels are never used for any selection.
"""
import argparse
import gc
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_siamese import HOLD, Siamese, load_split, loss_fn, predict, prep  # noqa: E402

# ----------------------------------------------------------------------------- search space
SPACE = {
    "cnx_t": dict(kind="siam", arch="convnext_tiny.fb_in22k_ft_in1k", size=[128, 160], lr_bb=[5e-5, 1e-4, 2e-4]),
    "cnx_s": dict(kind="siam", arch="convnext_small.fb_in22k_ft_in1k", size=[128, 160], lr_bb=[5e-5, 1e-4]),
    "dino_s": dict(kind="siam", arch="vit_small_patch14_dinov2.lvd142m", size=[126, 154, 182], lr_bb=[2e-5, 3e-5, 5e-5]),
    "dino_b": dict(kind="siam", arch="vit_base_patch14_dinov2.lvd142m", size=[126, 154], lr_bb=[1e-5, 2e-5]),
    "effb3": dict(kind="siam", arch="efficientnet_b3.ra2_in1k", size=[160, 192], lr_bb=[3e-4, 6e-4]),
    "r50": dict(kind="siam", arch="resnet50.a1_in1k", size=[128, 160], lr_bb=[2e-4, 4e-4]),
    "cnx_t_fpn": dict(kind="fpn", arch="convnext_tiny.fb_in22k_ft_in1k", size=[128, 160], lr_bb=[1e-4, 2e-4]),
    "r50_fpn": dict(kind="fpn", arch="resnet50.a1_in1k", size=[128, 160], lr_bb=[2e-4, 4e-4]),
}
COMMON = dict(lam=[0.5, 1.0, 2.0], smoothing=[0.0, 0.1], drop=[0.1, 0.3], lr_head=[1e-3], wd=[0.05])


def sample_cfg(fam, rng, cache):
    s = SPACE[fam]
    c = {"fam": fam, "kind": s["kind"], "arch": s["arch"],
         "size": int(rng.choice(s["size"])), "lr_bb": float(rng.choice(s["lr_bb"]))}
    for k, v in COMMON.items():
        c[k] = float(rng.choice(v))
    c["cache"] = cache
    return c


def cfg_id(c):
    return hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]


# ----------------------------------------------------------------------------- models
class SiameseFPN(nn.Module):
    """U-Net/FPN-style change decoder: per-scale fusion of [pre, post, post-pre], then a top-down
    decoder with lateral connections; head on pooled finest map + pooled deepest map."""

    def __init__(self, arch, pretrained, drop, dim=192):
        super().__init__()
        idx = (0, 1, 2, 3) if "convnext" in arch else (1, 2, 3, 4)
        self.bb = timm.create_model(arch, pretrained=pretrained, features_only=True, out_indices=idx)
        chs = self.bb.feature_info.channels()
        self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(3 * c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.GELU())
                                   for c in chs])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, bias=False),
                                                   nn.BatchNorm2d(dim), nn.GELU()) for _ in chs[:-1]])
        self.head = nn.Sequential(nn.LayerNorm(3 * dim), nn.Dropout(drop), nn.Linear(3 * dim, 512), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(512, 7))

    def forward(self, pre, post):
        B = pre.shape[0]
        fs = self.bb(torch.cat([pre, post]))
        fused = [m(torch.cat([f[:B], f[B:], f[B:] - f[:B]], 1)) for m, f in zip(self.fuse, fs)]
        x = fused[-1]
        deep = x.mean((2, 3))
        for i in range(len(fused) - 2, -1, -1):
            x = F.interpolate(x, size=fused[i].shape[-2:], mode="nearest") + fused[i]
            x = self.smooth[i](x)
        o = self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3)), deep], 1))
        return o[:, :4], o[:, 4:]


def build_model(cfg, dev):
    if cfg["kind"] == "fpn":
        m = SiameseFPN(cfg["arch"], True, cfg["drop"])
    else:
        m = Siamese(cfg["arch"], cfg["size"], True, cfg["drop"])
    return m.to(dev)


def norm_of(model, dev):
    pc = getattr(model.bb, "pretrained_cfg", None) or {}
    mean = torch.tensor(pc.get("mean", (0.485, 0.456, 0.406)), device=dev).view(1, 3, 1, 1)
    std = torch.tensor(pc.get("std", (0.229, 0.224, 0.225)), device=dev).view(1, 3, 1, 1)
    return mean, std


# ----------------------------------------------------------------------------- data
def load_data(args):
    imgs, y0 = {}, None
    for spec in args.cache:
        name, path = spec.split("=", 1)
        trp, trq, ytr, gtr, _ = load_split(path, args.train_split)
        tep, teq, yte, _, evte = load_split(path, args.test_split)
        imgs[name] = dict(trp=trp, trq=trq, tep=tep, teq=teq)
        if y0 is None:
            y0 = dict(ytr=ytr, gtr=gtr, yte=yte, evte=evte)
        else:
            assert len(ytr) == len(y0["ytr"]) and np.array_equal(ytr, y0["ytr"]) and np.array_equal(yte, y0["yte"]), (
                f"cache '{name}' has different rows/labels than the first cache; build it with the same "
                f"row filter (e.g. reuse the tight cache's black-crop mask)")
        print(f"cache {name}: train {len(ytr)} test {len(yte)}", flush=True)
    for spec in args.views:  # e.g. z64=tight:64 -> centre 64 px of the cached window, same rows/labels
        name, rest = spec.split("=", 1)
        base, c = rest.split(":")
        c = int(c)
        b = imgs[base]
        o = (b["trp"].shape[1] - c) // 2
        imgs[name] = {k: v[:, o:o + c, o:o + c].contiguous() for k, v in b.items()}
        print(f"view {name}: centre {c}px of '{base}' (shape {tuple(imgs[name]['trp'].shape[1:])})", flush=True)
    return imgs, y0


# ----------------------------------------------------------------------------- one run
def fit_predict(cfg, epochs, tr_idx, va_idx, img, ytr, dev, args, tta, want_test):
    torch.manual_seed(args.seed)
    model = build_model(cfg, dev)
    mean, std = norm_of(model, dev)
    bb = list(model.bb.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr_bb"]}, {"params": other, "lr": cfg["lr_head"]}],
                            weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    bs = args.bs
    spe = len(tr_idx) // bs
    total = spe * epochs
    warm = max(50, int(0.08 * total))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    rng = np.random.default_rng(args.seed)
    step, t0 = 0, time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_idx)
        for i in range(spe):
            idx = torch.from_numpy(perm[i * bs:(i + 1) * bs])
            mult = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * mult
            a, b = prep(img["trp"][idx], img["trq"][idx], cfg["size"], mean, std, dev, train=True)
            y = torch.from_numpy(ytr[idx.numpy()]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                c, o = model(a, b)
            loss = loss_fn(c, o, y, cfg["smoothing"], cfg["lam"], None)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
    train_sec = time.time() - t0
    vi = torch.from_numpy(va_idx)
    Pv = predict(model, img["trp"][vi], img["trq"][vi], cfg["size"], mean, std, dev, bs * 2, tta)
    Pt = predict(model, img["tep"], img["teq"], cfg["size"], mean, std, dev, bs * 2, tta) if want_test else None
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return Pv, Pt, train_sec


class Runner:
    def __init__(self, args, imgs, lab, dev):
        self.args, self.imgs, self.lab, self.dev = args, imgs, lab, dev
        os.makedirs(f"{args.out}/runs", exist_ok=True)
        os.makedirs(f"{args.out}/probs", exist_ok=True)
        self.splits = list(GroupKFold(5).split(np.zeros(len(lab["ytr"])), lab["ytr"], lab["gtr"]))
        self.t0 = time.time()
        self.last_sync = time.time()

    # ---- bookkeeping
    def name(self, cid, epochs, fold, frac):
        return f"{cid}_e{epochs}_f{fold}_fr{int(frac * 100)}"

    def load_results(self):
        out = []
        for f in glob.glob(f"{self.args.out}/runs/*.json"):
            try:
                out.append(json.load(open(f)))
            except Exception:
                pass
        return out

    def epoch_estimates(self):
        est = {}
        for r in self.load_results():
            if r.get("status") == "ok":
                est[(r["cfg"]["arch"], r["cfg"]["kind"], r["cfg"]["size"])] = r["sec_per_epoch_full"]
        return est

    def estimate(self, cfg, epochs, frac, want_test):
        e = self.epoch_estimates().get((cfg["arch"], cfg["kind"], cfg["size"]))
        if e is None:
            return 0.0
        return epochs * e * frac * 1.1 + (60 if want_test else 25)

    # ---- one run (resumable, failure-tolerant)
    def execute(self, cfg, epochs, fold, frac, tta, want_test):
        cid = cfg_id(cfg)
        nm = self.name(cid, epochs, fold, frac)
        path = f"{self.args.out}/runs/{nm}.json"
        if os.path.exists(path):
            return json.load(open(path))
        tr_idx, va_idx = self.splits[fold]
        if frac < 1.0:
            tr_idx = np.random.default_rng(self.args.seed).choice(tr_idx, int(len(tr_idx) * frac), replace=False)
        rec = {"id": cid, "cfg": cfg, "epochs": epochs, "fold": fold, "frac": frac, "tta": tta}
        t0 = time.time()
        try:
            Pv, Pt, tsec = fit_predict(cfg, epochs, tr_idx, va_idx, self.imgs[cfg["cache"]], self.lab["ytr"],
                                       self.dev, self.args, tta, want_test)
            yv = self.lab["ytr"][va_idx]
            rec.update(status="ok", val_f1=float(f1_score(yv, Pv.argmax(1), average="macro")),
                       val_per_class=f1_score(yv, Pv.argmax(1), average=None, labels=range(4)).round(4).tolist(),
                       sec_per_epoch_full=tsec / epochs / frac, sec_total=time.time() - t0)
            if want_test:
                pp = f"{self.args.out}/probs/{nm}.npz"
                np.savez_compressed(pp, val_idx=va_idx, val_proba=Pv, test_proba=Pt)
                rec["probs"] = pp
                rec["test_f1_monitor"] = float(f1_score(self.lab["yte"], Pt.argmax(1), average="macro"))
        except Exception as e:  # keep the 9-hour search alive
            rec.update(status="failed", error=f"{type(e).__name__}: {str(e)[:300]}", sec_total=time.time() - t0)
            gc.collect()
            torch.cuda.empty_cache()
        json.dump(rec, open(path, "w"), indent=1)
        tag = f"{cfg['fam']} s{cfg['size']} lr{cfg['lr_bb']:g} lam{cfg['lam']:g} ls{cfg['smoothing']:g} d{cfg['drop']:g}"
        if rec["status"] == "ok":
            print(f"  [{(time.time() - self.t0) / 3600:.2f}h] {nm} | {tag} | e{epochs} f{fold} | val F1 {rec['val_f1']:.4f} "
                  f"| {rec['sec_total']:.0f}s", flush=True)
        else:
            print(f"  [{(time.time() - self.t0) / 3600:.2f}h] FAILED {tag}: {rec['error']}", flush=True)
        if time.time() - self.last_sync > 1800:
            self.sync()
        return rec

    def sync(self):
        """Optionally push the small result files (json/npz, never weights) to GitHub."""
        self.last_sync = time.time()
        a = self.args
        if not a.repo:
            return
        try:
            dst = f"{a.repo}/results/search"
            shutil.copytree(a.out, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pt"))
            tok = os.environ.get("GH_TOKEN", "")
            url = f"https://{tok}@{a.remote}"
            for cmd in (["git", "add", "-f", "results/search"], ["git", "commit", "-m", "search: progress"],
                        ["git", "pull", "--rebase", url, "main"], ["git", "push", url, "main"]):
                subprocess.run(cmd, cwd=a.repo, capture_output=True, timeout=300)
            print("  (synced results to GitHub)", flush=True)
        except Exception as e:
            print(f"  (sync skipped: {type(e).__name__})", flush=True)


# ----------------------------------------------------------------------------- stages
def board(rs, title, n=15):
    ok = sorted([r for r in rs if r.get("status") == "ok"], key=lambda r: -r["val_f1"])
    print(f"\n--- {title}: top {min(n, len(ok))} of {len(ok)} ok runs ---")
    for r in ok[:n]:
        c = r["cfg"]
        print(f"  {r['val_f1']:.4f} | {c['fam']:9s} s{c['size']:<3d} lr{c['lr_bb']:<7g} lam{c['lam']:<3g} ls{c['smoothing']:<4g} "
              f"drop{c['drop']:<4g} | e{r['epochs']} fold{r['fold']} {r['sec_total']:.0f}s")
    bad = [r for r in rs if r.get("status") == "failed"]
    if bad:
        print(f"  ({len(bad)} failed, e.g. {bad[0]['cfg']['fam']}: {bad[0]['error']})")


def stage1(R, deadline):
    a = R.args
    print(f"\n=== STAGE 1: screen {a.n1} configs, {a.e1} epochs, {int(a.s1_frac * 100)}% of fold-0 train ===", flush=True)
    rng = np.random.default_rng(a.seed)
    fams, names, cfgs, seen, i = list(SPACE), list(R.imgs), [], set(), 0
    while len(cfgs) < a.n1:
        c = sample_cfg(fams[i % len(fams)], rng, names[(i // len(fams)) % len(names)])
        i += 1
        if cfg_id(c) not in seen:
            seen.add(cfg_id(c))
            cfgs.append(c)
    for c in cfgs:
        if time.time() + R.estimate(c, a.e1, a.s1_frac, False) > deadline:
            print("  stage-1 time budget reached for", c["fam"], flush=True)
            continue
        R.execute(c, a.e1, 0, a.s1_frac, 1, False)
    rs = [r for r in R.load_results() if r["epochs"] == a.e1 and r["frac"] == a.s1_frac]
    board(rs, "stage 1")
    R.sync()


def stage2(R, deadline):
    a = R.args
    print(f"\n=== STAGE 2: refine top {a.k2} (max 2 per family), {a.e2} epochs, fold 0, full data ===", flush=True)
    rs = [r for r in R.load_results() if r["epochs"] == a.e1 and r["frac"] == a.s1_frac and r["status"] == "ok"]
    rs.sort(key=lambda r: -r["val_f1"])
    chosen, per = [], {}
    for r in rs:
        if per.get(r["cfg"]["fam"], 0) < 2 and len(chosen) < a.k2:
            chosen.append(r["cfg"])
            per[r["cfg"]["fam"]] = per.get(r["cfg"]["fam"], 0) + 1
    for c in chosen:
        if time.time() + R.estimate(c, a.e2, 1.0, True) > deadline:
            print("  stage-2 time budget reached", flush=True)
            continue
        R.execute(c, a.e2, 0, 1.0, a.tta, True)
    board([r for r in R.load_results() if r["epochs"] == a.e2 and r["frac"] == 1.0 and r["fold"] == 0], "stage 2")
    R.sync()


def finalists(R):
    a = R.args
    rs = [r for r in R.load_results() if r["epochs"] == a.e2 and r["frac"] == 1.0 and r["fold"] == 0
          and r["status"] == "ok"]
    rs.sort(key=lambda r: -r["val_f1"])
    best_per_fam, rest = [], []
    seen = set()
    for r in rs:
        (rest if r["cfg"]["fam"] in seen else best_per_fam).append(r)
        seen.add(r["cfg"]["fam"])
    return [r["cfg"] for r in (best_per_fam + rest)]


def stage3(R, deadline):
    a = R.args
    print(f"\n=== STAGE 3: folds 1-4 for up to {a.m3} finalists (diverse first), model-major ===", flush=True)
    done = 0
    for c in finalists(R):
        if done >= a.m3:
            break
        r0 = json.load(open(f"{a.out}/runs/{R.name(cfg_id(c), a.e2, 0, 1.0)}.json"))
        need = 4 * r0["sec_total"] * 1.05
        todo = [f for f in range(1, 5) if not os.path.exists(f"{a.out}/runs/{R.name(cfg_id(c), a.e2, f, 1.0)}.json")]
        if todo and time.time() + len(todo) * r0["sec_total"] * 1.05 > deadline:
            print(f"  skip {c['fam']} s{c['size']} (needs ~{need / 60:.0f} min, not enough time left)", flush=True)
            continue
        for f in todo:
            R.execute(c, a.e2, f, 1.0, a.tta, True)
        done += 1
    R.sync()


# ----------------------------------------------------------------------------- stacking
def tune_offsets(L, y, w, b0):
    score = lambda b: f1_score(y, (L + b).argmax(1), average="macro", sample_weight=w)
    b = b0.copy()
    grid = np.linspace(-1.5, 1.5, 31)
    for _ in range(3):
        for k in (1, 2, 3):
            best = max((score(np.where(np.arange(4) == k, b + d, b)), d) for d in grid)
            b[k] += best[1]
    return b, score(b)


def stack(R):
    a, lab = R.args, R.lab
    ytr, gtr, yte, evte = lab["ytr"], lab["gtr"], lab["yte"], lab["evte"]
    N = len(ytr)
    by = {}
    for r in R.load_results():
        if r["epochs"] == a.e2 and r["frac"] == 1.0 and r["status"] == "ok" and r.get("probs"):
            by.setdefault(r["id"], {})[r["fold"]] = r
    oof, tst, meta = [], [], []
    for cid, folds in by.items():
        if len(folds) < 5:
            continue
        P, T = np.zeros((N, 4), np.float32), []
        for f in range(5):
            z = np.load(folds[f]["probs"])
            P[z["val_idx"]] = z["val_proba"]
            T.append(z["test_proba"])
        oof.append(P)
        tst.append(np.mean(T, 0))
        meta.append(folds[0]["cfg"])
    if not oof:
        print("\nno model has all 5 folds yet - nothing to stack")
        return
    print(f"\n=== STACK: {len(oof)} complete models ===")
    for c, P in zip(meta, oof):
        print(f"  {c['fam']:9s} s{c['size']} OOF macro-F1 {f1_score(ytr, P.argmax(1), average='macro'):.4f}")
    hold = HOLD / HOLD.sum()
    tp = np.bincount(ytr, minlength=4) / N
    pc = hold / tp
    w = pc[ytr]  # reweight the balanced OOF to the hold class mix
    Z = lambda L: np.hstack([np.log(np.clip(p, 1e-6, 1)) for p in L])
    Pm_oof, Pm_te = np.mean(oof, 0), np.mean(tst, 0)
    Ps_oof = cross_val_predict(LogisticRegression(C=1.0, max_iter=500), Z(oof), ytr, groups=gtr,
                               cv=GroupKFold(5), method="predict_proba")
    Ps_te = LogisticRegression(C=1.0, max_iter=500).fit(Z(oof), ytr).predict_proba(Z(tst))

    cands = {}
    for nm, Po, Pt in (("mean", Pm_oof, Pm_te), ("stack", Ps_oof, Ps_te)):
        Lo, Lt = np.log(Po + 1e-9), np.log(Pt + 1e-9)
        cands[f"{nm}+prior"] = (f1_score(ytr, (Lo + np.log(pc)).argmax(1), average="macro", sample_weight=w),
                                (Lt + np.log(pc)).argmax(1), None)
        b, sc = tune_offsets(Lo, ytr, w, np.log(pc))
        cands[f"{nm}+tuned"] = (sc, (Lt + b).argmax(1), (b - np.log(pc)).round(3).tolist())
    best = max(cands, key=lambda k: cands[k][0])  # chosen on OOF only
    print("\ncandidate | OOF (hold-reweighted) | test (monitoring)")
    out = {"n_models": len(oof), "models": meta, "chosen_on_oof": best, "candidates": {}}
    for k, (sc, pred, off) in cands.items():
        tf = f1_score(yte, pred, average="macro")
        print(f"  {k:14s} {sc:.4f} | {tf:.4f}{'   <-- chosen' if k == best else ''}")
        out["candidates"][k] = {"oof_f1": float(sc), "test_f1": float(tf), "offsets": off}
    pred = cands[best][1]
    out["final"] = {"test_macro_f1": float(f1_score(yte, pred, average="macro")),
                    "per_class_f1": f1_score(yte, pred, average=None).round(4).tolist(),
                    "confusion": confusion_matrix(yte, pred).tolist(),
                    "per_event_macro_f1": {e: float(f1_score(yte[evte == e], pred[evte == e], average="macro"))
                                           for e in np.unique(evte) if (evte == e).sum() > 50}}
    print("\nFINAL test macro-F1:", round(out["final"]["test_macro_f1"], 4), "| per-class", out["final"]["per_class_f1"])
    print(np.array(out["final"]["confusion"]))
    json.dump(out, open(f"{a.out}/final_results.json", "w"), indent=2)
    np.save(f"{a.out}/final_test_pred.npy", pred)
    np.save(f"{a.out}/final_test_proba_mean.npy", Pm_te)
    R.sync()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", nargs="+", required=True, help="name=path ... (first one defines rows/labels)")
    ap.add_argument("--views", nargs="*", default=[], help="in-memory zoom views: name=basecache:centre_px")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all", choices=["1", "2", "3", "stack", "all"])
    ap.add_argument("--hours", type=float, default=8.5)
    ap.add_argument("--split", type=float, nargs=3, default=[0.2, 0.3, 0.5], help="budget share of stages 1/2/3")
    ap.add_argument("--n1", type=int, default=24)
    ap.add_argument("--e1", type=int, default=3)
    ap.add_argument("--s1-frac", type=float, default=0.5)
    ap.add_argument("--k2", type=int, default=6)
    ap.add_argument("--e2", type=int, default=8)
    ap.add_argument("--m3", type=int, default=4)
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-split", default="train_bal")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--repo", default=None, help="local clone to push results to (needs GH_TOKEN env var)")
    ap.add_argument("--remote", default="github.com/D3EX/xbd-damage-assessment.git")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    imgs, lab = load_data(args)
    R = Runner(args, imgs, lab, dev)
    B = args.hours * 3600
    sp = np.cumsum(args.split) / sum(args.split)
    d1, d2, d3 = R.t0 + sp[0] * B, R.t0 + sp[1] * B, R.t0 + B - 8 * 60  # keep ~8 min for the stack

    if args.stage in ("1", "all"):
        stage1(R, d1)
    if args.stage in ("2", "all"):
        stage2(R, d2)
    if args.stage in ("3", "all"):
        stage3(R, d3)
    if args.stage in ("stack", "all"):
        stack(R)
    print(f"\ndone in {(time.time() - R.t0) / 3600:.2f}h")


if __name__ == "__main__":
    main()
