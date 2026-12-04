"""Utilitaires transverses : constantes, graines, traçabilité."""
from __future__ import annotations

import hashlib
import platform
import random

import numpy as np

CLASS_NAMES = ("no-damage", "minor-damage", "major-damage", "destroyed")
N_CLASSES = len(CLASS_NAMES)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fixe les graines Python / NumPy / PyTorch (si installé)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def array_md5(a: np.ndarray) -> str:
    """Empreinte MD5 d'un tableau (utile pour prouver qu'un split est identique)."""
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def jsonable(o):
    """Convertit récursivement NumPy/dataclasses en types sérialisables JSON."""
    import dataclasses

    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        o = dataclasses.asdict(o)
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def env_info() -> dict:
    """Versions des bibliothèques clés, pour la reproductibilité."""
    info = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("torch", "sklearn", "cv2", "scipy"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            info[mod] = None
    return info
