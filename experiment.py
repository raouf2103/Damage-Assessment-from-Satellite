"""Reproductibilité : empreinte du split, informations d'environnement, journal d'expériences (hyperparamètres, graines, résultats)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time


def split_fingerprint(meta) -> str:
    """Empreinte MD5 de l'affectation (image, bâtiment) -> split : deux notebooks avec la même empreinte évaluent sur les mêmes données."""
    cols = [c for c in ("part", "pair_id", "fi", "split") if c in meta.columns]
    s = meta[cols].astype(str).agg("|".join, axis=1).sort_values().str.cat(sep="\n")
    return hashlib.md5(s.encode()).hexdigest()


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "torch", "torchvision"):
        try:
            m = __import__(mod); info[mod] = getattr(m, "__version__", "?")
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except Exception:
        pass
    return info


class ExperimentLog:
    """Journal JSON-lines : une ligne par entraînement (nom, configuration complète, graine, métriques, durée, environnement)."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def log(self, name: str, config: dict, metrics: dict, seconds: float | None = None, **extra):
        rec = {"name": name, "config": config, "metrics": metrics, "seconds": seconds, "env": env_info(), **extra}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        return rec

    def read(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
