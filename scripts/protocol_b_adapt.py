#!/usr/bin/env python
"""
protocol_b_adapt.py - can a few cheap adaptation steps lift the fine-tuned model on an UNSEEN hurricane?

Same protocol and data as protocol_b_ft.py (pooled train_bal + test crops, leave-one-hurricane-out, variants
"hurricanes" / "all", class-balanced sampling). For each (variant, held-out hurricane, seed) ONE base model is
trained, then several adaptations are evaluated on top of it, all on the held-out hurricane's test-split crops:

  base        raw argmax (reproduces protocol_b_ft.py when the seed and steps match)
  em          label-free prior adaptation: class prior of the unseen event estimated with EM, posteriors reweighted
              (fixed setting damp = 1; the other --damp values are a sensitivity check, do not select on them)
  adabn       label-free: BatchNorm statistics recomputed on the unlabeled target crops. Only models that contain
              BatchNorm layers are affected (the ConvNeXt-FPN fusion/decoder; DINOv2-S has none -> skipped)
  adabn+em    both of the above
  ft_n<N>     N labeled crops of the held-out hurricane (drawn from ITS train_bal crops, which protocol B never
              uses and which come from other images than the test crops), a short low-learning-rate fine-tuning on
              source + target crops. --draws different random draws per N; the mean and std are reported.
              N = 0 is the control: the same extra steps on source crops only. Without it a gain cannot be told
              apart from "200 more training steps at a low learning rate".

Notes
  * The adaptation hyper-parameters (--ft-steps, --ft-lr-scale, --ft-mix) are fixed in advance. Do not tune them on
    the held-out hurricane's score; if you tune them, do it on a third event or on a separate validation split.
  * The labeled pool comes from train_bal, which is class-balanced: it is easier than labeling random buildings of a
    new event (natural mix, mostly no-damage). Say so when you report the curve.
  * Resumable: every finished (variant, held, seed) writes <out>/runs/<name>.json and is skipped on restart.

Example (Kaggle, GPU; about 20-25 min per (variant, hurricane) with the defaults)
  python scripts/protocol_b_adapt.py --cache $CACHE --search results/search --id c6dfc61b \
      --out /kaggle/working/pba --tag protocol_b_adapt --hours 4 --repo /kaggle/working/repo
  # the ConvNeXt-FPN finalist has BatchNorm layers, so AdaBN does something there:
  python scripts/protocol_b_adapt.py ... --id c5e44bee --out /kaggle/working/pba_fpn --tag protocol_b_adapt_fpn
"""
import argparse
import copy
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from adapt_utils import adjust, class_share, draw_labeled, em_prior, metrics  # noqa: E402
from finetune_siamese import load_split, loss_fn, prep  # noqa: E402
from protocol_b_ft import HURR, majority_macro_f1  # noqa: E402
from train_full_v2 import fit, predict_rows, sync  # noqa: E402

SHORT = {"hurricane-matthew": "Matthew", "hurricane-michael": "Michael", "hurricane-harvey": "Harvey"}


# ----------------------------------------------------------------------------- adaptation methods
def bn_modules(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def adabn(model, P, Q, rows, size, mean, std, dev, bs=128):
    """Recompute every BatchNorm running statistic on the unlabeled target crops (cumulative average).
    Returns False (model untouched) when the model has no BatchNorm layers."""
    bns = bn_modules(model)
    if not bns:
        return False
    old = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average over all target batches
    model.eval()
    for m in bns:
        m.train()  # only the BN layers use batch statistics; dropout stays off
    for i in range(0, len(rows), bs):
        r = torch.from_numpy(rows[i:i + bs])
        a, b = prep(P[r], Q[r], size, mean, std, dev, train=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            model(a, b)
    for m, mo in zip(bns, old):
        m.momentum = mo
    model.eval()
    return True


def finetune_target(model, cfg, P, Q, rows_src, y_src, rows_lab, y_lab, steps, lr_scale, mix, alpha, bs,
                    mean, std, dev, seed):
    """Short fine-tuning on a mix of source crops (class-balanced like the base training) and the few labeled
    target crops. The learning rates are the base ones times lr_scale, cosine to zero, no warm-up."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    bb = list(model.bb.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr_bb"] * lr_scale},
                             {"params": other, "lr": cfg["lr_head"] * lr_scale}], weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    cnt = np.bincount(y_src, minlength=4).astype(float)
    w = cnt[y_src] ** -alpha
    w /= w.sum()
    has_t = len(rows_lab) > 0  # no labeled crops = control: the same extra steps on source crops only
    n_t = max(1, int(round(bs * mix))) if has_t else 0
    n_s = bs - n_t
    model.train()
    for step in range(steps):
        mult = 0.5 * (1 + np.cos(np.pi * step / max(1, steps)))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * mult
        ps = rng.choice(len(rows_src), n_s, p=w)
        pt = rng.integers(0, len(rows_lab), n_t) if has_t else np.zeros(0, dtype=np.int64)
        idx = torch.from_numpy(np.concatenate([rows_src[ps], rows_lab[pt]]))
        yy = torch.from_numpy(np.concatenate([y_src[ps], y_lab[pt]])).to(dev)
        a, b = prep(P[idx], Q[idx], cfg["size"], mean, std, dev, train=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            c, o = model(a, b)
        loss = loss_fn(c, o, yy, cfg["smoothing"], cfg["lam"], None)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    model.eval()


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ----------------------------------------------------------------------------- reporting
def summarise(results, args):
    """Mean over the held-out hurricanes (after averaging the seeds of each one)."""
    out = {}
    for variant in args.variants:
        recs = [r for (v, h, s), r in results.items() if v == variant]
        if not recs:
            continue
        per = {}
        for h in args.held:
            rs = [r for r in recs if r["held"] == h]
            if not rs:
                continue
            for name in rs[0]["methods"]:
                per.setdefault(name, {})[h] = float(np.mean([r["methods"][name]["macro_f1"] for r in rs if name in r["methods"]]))
            for n, c in rs[0].get("curve", {}).items():
                per.setdefault(f"ft_n{n}", {})[h] = float(np.mean([r["curve"][n]["macro_f1_mean"] for r in rs if n in r["curve"]]))
        out[variant] = {name: {"per_event": d, "mean": float(np.mean(list(d.values())))} for name, d in per.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--search", required=True, help="autosearch output with runs/<id>_e8_f0_fr100.json")
    ap.add_argument("--id", default="c6dfc61b", help="config id of the model (c6dfc61b DINOv2-S, c5e44bee ConvNeXt-FPN)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="protocol_b_adapt")
    ap.add_argument("--variants", nargs="+", default=["hurricanes", "all"], choices=["hurricanes", "all"])
    ap.add_argument("--held", nargs="+", default=HURR)
    ap.add_argument("--steps", type=int, default=3000, help="base training steps (as protocol_b_ft.py)")
    ap.add_argument("--alpha", type=float, default=1.0, help="1 = fully class-balanced sampling")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--damp", type=float, nargs="+", default=[1.0, 0.5], help="EM prior reweighting; first = main setting")
    ap.add_argument("--floor", type=float, default=1e-3, help="minimum estimated class prior")
    ap.add_argument("--no-adabn", action="store_true")
    ap.add_argument("--no-ft", action="store_true", help="skip the few-label fine-tuning")
    ap.add_argument("--n-labels", type=int, nargs="+", default=[0, 50, 200, 800],
                    help="labeled target crops; 0 = control (same extra steps, source crops only)")
    ap.add_argument("--draws", type=int, default=2, help="random draws of the labeled crops per N")
    ap.add_argument("--ft-steps", type=int, default=200)
    ap.add_argument("--ft-lr-scale", type=float, default=0.2)
    ap.add_argument("--ft-mix", type=float, default=0.25, help="share of target crops in a fine-tuning batch")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--remote", default="github.com/D3EX/xbd-damage-assessment.git")
    args = ap.parse_args()
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")  # a missing GH_TOKEN must fail fast, not wait 5 min for a password

    t_start = time.time()
    deadline = t_start + args.hours * 3600 - 8 * 60
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.out}/runs", exist_ok=True)
    os.makedirs(f"{args.out}/probs", exist_ok=True)
    cfg = json.load(open(f"{args.search}/runs/{args.id}_e8_f0_fr100.json"))["cfg"]
    print(f"model {args.id}: {cfg['fam']} s{cfg['size']} | base steps {args.steps} | alpha {args.alpha}", flush=True)

    a_pre, a_post, a_y, _, a_ev = load_split(args.cache, "train_bal")
    b_pre, b_post, b_y, _, b_ev = load_split(args.cache, "test")
    P, Q = torch.cat([a_pre, b_pre]), torch.cat([a_post, b_post])
    del a_pre, a_post, b_pre, b_post
    gc.collect()
    y = np.concatenate([a_y, b_y])
    ev = np.concatenate([a_ev, b_ev])
    is_test = np.concatenate([np.zeros(len(a_y), bool), np.ones(len(b_y), bool)])
    print(f"pooled {len(y)} crops | events: {dict(zip(*np.unique(ev, return_counts=True)))}", flush=True)

    results, sec = {}, None
    for variant in args.variants:
        for held in args.held:
            for seed in args.seeds:
                nm = f"{held}_{variant}_s{seed}"
                path = f"{args.out}/runs/{nm}.json"
                if os.path.exists(path):
                    results[(variant, held, seed)] = json.load(open(path))
                    continue
                if sec is not None and time.time() + sec * 1.1 > deadline:
                    print(f"  time budget: skip {nm}", flush=True)
                    continue
                tr = (ev != held) if variant == "all" else (np.isin(ev, HURR) & (ev != held))
                te = (ev == held) & is_test
                pool = np.flatnonzero((ev == held) & ~is_test)  # labeled-target pool: held event, train_bal crops
                rows_tr, rows_te = np.flatnonzero(tr), np.flatnonzero(te)
                y_tr, yt = y[rows_tr], y[rows_te]
                print(f"\n=== {nm} | train {len(rows_tr)} {np.bincount(y_tr, minlength=4).tolist()} | "
                      f"test {len(rows_te)} {np.bincount(yt, minlength=4).tolist()} | labeled pool {len(pool)} "
                      f"| [{(time.time() - t_start) / 3600:.2f}h]", flush=True)
                t0 = time.time()
                a = copy.copy(args)
                a.seed = seed
                model, mean, std, _ = fit(cfg, P, Q, rows_tr, y_tr, args.steps, args.alpha, a, dev)

                def predict():
                    return predict_rows(model, P, Q, rows_te, cfg["size"], mean, std, dev, args.bs * 2, args.tta)

                cnt = np.bincount(y_tr, minlength=4).astype(float)
                eff = cnt ** (1 - args.alpha)
                train_prior = eff / eff.sum()  # class mix the model was effectively trained on
                probs, methods = {}, {}

                def add(name, Pm):
                    probs[name] = Pm.astype(np.float32)
                    methods[name] = metrics(yt, Pm)
                    print(f"  {name:14s} macro-F1 {methods[name]['macro_f1']:.4f} | per-class {methods[name]['per_class_f1']}", flush=True)

                def add_em(prefix, Pm):
                    est = em_prior(Pm, train_prior, floor=args.floor)
                    for d in args.damp:
                        add(f"{prefix}_damp{d:g}", adjust(Pm, train_prior, est, d))
                    return est

                Pb = predict().astype(np.float64)
                add("base", Pb)
                est = add_em("em", Pb)
                print(f"  prior: true {class_share(yt).round(3).tolist()} | EM estimate {est.round(3).tolist()}", flush=True)

                orig = snapshot(model)
                if not args.no_adabn:
                    if adabn(model, P, Q, rows_te, cfg["size"], mean, std, dev):
                        Pa = predict().astype(np.float64)
                        add("adabn", Pa)
                        add_em("adabn+em", Pa)
                        model.load_state_dict(orig)
                    else:
                        print("  adabn: model has no BatchNorm layers -> skipped", flush=True)

                curve = {}
                if not args.no_ft and len(pool):
                    for n in args.n_labels:
                        runs = []
                        for dr in range(args.draws):
                            sd = 1000 * seed + 17 * n + dr
                            lab = draw_labeled(pool, n, np.random.default_rng(sd))
                            model.load_state_dict(orig)
                            finetune_target(model, cfg, P, Q, rows_tr, y_tr, lab, y[lab], args.ft_steps,
                                            args.ft_lr_scale, args.ft_mix, args.alpha, args.bs, mean, std, dev, sd)
                            Pf = predict().astype(np.float64)
                            m = metrics(yt, Pf)
                            runs.append({"draw": dr, "n_used": int(len(lab)),
                                         "labeled_class_counts": np.bincount(y[lab], minlength=4).tolist(),
                                         "macro_f1": m["macro_f1"], "per_class_f1": m["per_class_f1"]})
                            probs[f"ft_n{n}_d{dr}"] = Pf.astype(np.float32)
                        f1s = [r["macro_f1"] for r in runs]
                        curve[str(n)] = {"macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)), "runs": runs}
                        print(f"  ft N={n:<5d} macro-F1 {np.mean(f1s):.4f} +/- {np.std(f1s):.4f} over {args.draws} draws "
                              f"(base {methods['base']['macro_f1']:.4f})", flush=True)
                    model.load_state_dict(orig)

                del model, orig
                gc.collect()
                torch.cuda.empty_cache()
                sec = time.time() - t0
                rec = {"name": nm, "held": held, "variant": variant, "seed": seed, "id": args.id, "steps": args.steps,
                       "alpha": args.alpha, "n_train": int(len(rows_tr)), "n_test": int(len(rows_te)),
                       "n_label_pool": int(len(pool)), "test_class_counts": np.bincount(yt, minlength=4).tolist(),
                       "majority_macro_f1": float(majority_macro_f1(yt)),
                       "train_prior": train_prior.round(4).tolist(), "true_prior": class_share(yt).round(4).tolist(),
                       "em_prior": est.round(4).tolist(),
                       "adapt": {"ft_steps": args.ft_steps, "ft_lr_scale": args.ft_lr_scale, "ft_mix": args.ft_mix,
                                 "draws": args.draws, "damp": args.damp, "floor": args.floor},
                       "methods": methods, "curve": curve, "sec_total": sec}
                np.savez_compressed(f"{args.out}/probs/{nm}.npz", rows=rows_te, y=yt, proba=probs["base"],
                                    **{k: v for k, v in probs.items() if k != "base"})
                json.dump(rec, open(path, "w"), indent=1)
                results[(variant, held, seed)] = rec
                print(f"  done in {sec / 60:.0f} min", flush=True)
                sync(args)

    summary = summarise(results, args)
    print("\n=== PROTOCOL B with adaptation, macro-F1 on the unseen hurricane (mean over the held-out hurricanes) ===")
    for variant, d in summary.items():
        print(f"  train on {variant}:")
        for name, v in d.items():
            cells = " | ".join(f"{SHORT.get(h, h)} {x:.3f}" for h, x in v["per_event"].items())
            print(f"    {name:16s} {cells} | mean {v['mean']:.3f}")
    json.dump(summary, open(f"{args.out}/protocol_b_adapt.json", "w"), indent=2)
    sync(args, f"{args.tag}: results")
    print(f"\ndone in {(time.time() - t_start) / 3600:.2f}h")


if __name__ == "__main__":
    main()