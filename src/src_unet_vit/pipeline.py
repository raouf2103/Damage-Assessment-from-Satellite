"""Orchestration : exécution avec reprise automatique, benchmark de vitesse, reprise depuis une session précédente."""
from __future__ import annotations

import glob
import json
import os
import shutil
from dataclasses import replace

import numpy as np
import torch
from sklearn.metrics import f1_score

from .train import FinetuneConfig, ckpt_name, predict_logits, train_siamese


def copy_resume_files(resume_dir: str | None, out_dir: str, log=print) -> int:
    """Copie les checkpoints et logits d'une session précédente (dataset Kaggle attaché) vers out_dir."""
    if not resume_dir or not os.path.isdir(resume_dir):
        return 0
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for pat in ("*.pth", "logits_*.npz"):
        for p in glob.glob(os.path.join(resume_dir, "**", pat), recursive=True):
            dst = os.path.join(out_dir, os.path.basename(p))
            if not os.path.exists(dst):
                shutil.copy(p, dst)
                n += 1
    log(f"Reprise : {n} fichier(s) copié(s) depuis {resume_dir}")
    return n


def run_or_resume(cfg: FinetuneConfig, train, test, idx_fit, idx_val, device, out_dir: str, tta: int = 8, class_weights=None, log=print) -> dict:
    """Entraîne une configuration, ou recharge son résultat si checkpoint + logits existent déjà.

    Retourne {"val": logits, "test": logits, "ckpt": chemin, "history": [...], "val_f1": macro-F1 de validation}.
    Les logits sont calculés avec TTA (par défaut 8 symétries).
    """
    stem = ckpt_name(cfg)[:-4]
    ckpt, lg = os.path.join(out_dir, stem + ".pth"), os.path.join(out_dir, f"logits_{stem}.npz")
    if os.path.exists(ckpt) and os.path.exists(lg):
        z = np.load(lg)
        hist = json.loads(str(z["history"])) if "history" in z.files else []
        val, tst = z["val"], z["test"]
        log(f"[{stem}] résultat déjà présent -> rechargé")
    else:
        model, hist, ckpt = train_siamese(train.pre, train.post, train.y, idx_fit, idx_val, cfg, device, out_dir, class_weights, log)
        val = predict_logits(model, train.pre, train.post, idx_val, cfg, device, tta=tta)
        tst = predict_logits(model, test.pre, test.post, np.arange(len(test)), cfg, device, tta=tta)
        np.savez(lg, val=val, test=tst, history=np.array(json.dumps(hist)))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    val_f1 = float(f1_score(train.y[idx_val], val.argmax(1), average="macro"))
    return {"val": val, "test": tst, "ckpt": ckpt, "history": hist, "val_f1": val_f1}


def benchmark_sec_per_step(cfg: FinetuneConfig, train, idx_fit, idx_val, device, tmp_dir: str, n_steps: int = 15) -> float:
    """Mesure le temps moyen d'un pas d'entraînement (secondes) sur n_steps pas, pour planifier le budget."""
    bcfg = replace(cfg, epochs=1, patience=1, tag="bench", ema_decay=0.0)
    n = min(len(idx_fit), n_steps * bcfg.batch_size)
    model, hist, _ = train_siamese(train.pre, train.post, train.y, idx_fit[:n], idx_val[:64], bcfg, device, tmp_dir, log=lambda *_: None)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return hist[0]["seconds"] / max(1, int(np.ceil(n / bcfg.batch_size)))
