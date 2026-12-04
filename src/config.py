"""Paramètres communs : classes, couleurs, chemins (Kaggle ou local)."""
from __future__ import annotations

import glob
import os

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = 4
COLORS_RGB = [(46, 204, 113), (241, 196, 15), (230, 126, 34), (231, 76, 60)]  # vert, jaune, orange, rouge
# nom du dossier xBD -> split officiel
OFFICIAL = {"tier1": "train", "tier3": "train", "train": "train", "test": "test", "hold": "hold"}


def xbd_root() -> str:
    """Racine du jeu xBD brut (dossiers tier1/tier3/test/hold avec images/ et labels/)."""
    r = os.environ.get("XBD_ROOT")
    if r and os.path.isdir(r):
        return r
    cands = ["/kaggle/input/datasets/hieuhm31/xbd-dataset", *glob.glob("/kaggle/input/*/xbd-dataset"),
             *glob.glob("/kaggle/input/datasets/*/xbd-dataset"), *glob.glob("/kaggle/input/xbd*")]
    for c in cands:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError("xBD introuvable : définissez XBD_ROOT (dossier contenant tier1/tier3/test/hold).")


def out_dir() -> str:
    d = os.environ.get("XBD_OUT") or ("/kaggle/working/xbd_v2" if os.path.isdir("/kaggle/working") else "./outputs_v2")
    os.makedirs(d, exist_ok=True)
    return d


def prepared_dir(for_write: bool = False) -> str:
    """Dossier du dataset préparé (créé par le notebook 02). Lecture : cherche aussi dans /kaggle/input."""
    e = os.environ.get("XBD_PREPARED")
    if e:
        return e
    if for_write:
        return "/kaggle/working/xbd_prepared" if os.path.isdir("/kaggle/working") else "./xbd_prepared"
    cands = ["/kaggle/working/xbd_prepared", "./xbd_prepared", *glob.glob("/kaggle/input/*/xbd_prepared"),
             *glob.glob("/kaggle/input/datasets/*/*/xbd_prepared"), *glob.glob("/kaggle/input/*"),
             *glob.glob("/kaggle/input/datasets/*/*")]
    for c in cands:
        if os.path.exists(os.path.join(c, "meta.csv")) and os.path.exists(os.path.join(c, "pre.npy")):
            return c
    raise FileNotFoundError("Dataset préparé introuvable : lancez le notebook 02 ou définissez XBD_PREPARED.")


def bootstrap_repo() -> str:
    """Ajoute src/ du dépôt à sys.path (Kaggle : dataset uploadé ; local : dossier courant)."""
    import sys
    cands = [os.environ.get("XBD_REPO", ""), os.getcwd(), os.path.dirname(os.getcwd()), *glob.glob("/kaggle/input/*/xbd_v2"),
             *glob.glob("/kaggle/input/datasets/*/*/xbd_v2"), *glob.glob("/kaggle/input/*/*/xbd_v2")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "src", "xbdp")):
            if os.path.join(c, "src") not in sys.path:
                sys.path.insert(0, os.path.join(c, "src"))
            return c
    raise FileNotFoundError("Dépôt xbd_v2 introuvable : définissez XBD_REPO.")
