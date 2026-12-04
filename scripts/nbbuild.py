"""Mini constructeur de notebooks (sans nbformat)."""
import json


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def save(path, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


SETUP = '''
import os, sys, glob, json, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("XBD_ROOT", "/kaggle/input/datasets/hieuhm31/xbd-dataset")   # données xBD brutes
os.environ.setdefault("QUICK", "0")                                                 # "1" = essai très rapide de bout en bout
QUICK = os.environ["QUICK"] == "1"
for c in [os.environ.get("XBD_REPO", ""), os.getcwd(), os.path.dirname(os.getcwd()), *glob.glob("/kaggle/input/*/xbd_v2"),
          *glob.glob("/kaggle/input/datasets/*/*/xbd_v2"), *glob.glob("/kaggle/input/*/*/xbd_v2")]:
    if c and os.path.isdir(os.path.join(c, "src", "xbdp")):
        sys.path.insert(0, os.path.join(c, "src")); REPO = c; break
else:
    raise FileNotFoundError("Dépôt xbd_v2 introuvable : ajoutez-le comme dataset Kaggle ou définissez XBD_REPO.")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from xbdp import config, io, catalog, quality, sampling, crops, audit, descriptors, metrics, prior
from xbdp.config import CLASSES, COLORS_RGB, out_dir
OUT = out_dir(); os.makedirs(f"{OUT}/fig", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})
print("dépôt :", REPO, "| sorties :", OUT, "| QUICK =", QUICK)
'''


LOAD = '''
from xbdp.prepared import Prepared
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
P = Prepared(); print(P.path, len(P), "vignettes | taille", P.info["size"])
y_all = P.meta.sort_values("row").cls.to_numpy(); disaster = P.meta.sort_values("row").disaster.to_numpy()
group = (P.meta.sort_values("row").part + "/" + P.meta.sort_values("row").pair_id).to_numpy()
tr, va, te = P.index("train"), P.index("val"), P.index("test")
tr_clean = P.index("train", clean=True)
train_prior = np.bincount(y_all[tr], minlength=4) / len(tr)
os.makedirs(f"{OUT}/probs", exist_ok=True)
RESULTS = []
def evaluate(name, pv, pt, probs_v=None, probs_t=None, note=""):
    """pv/pt = classes prédites sur val/test. Enregistre les scores et (si fournies) les probabilités pour le notebook 08."""
    sv, st = metrics.scores(y_all[va], pv), metrics.scores(y_all[te], pt)
    RESULTS.append({"modèle": name, "val macro-F1": sv["macro_f1"], "test macro-F1": st["macro_f1"], "test bal-acc": st["bal_acc"], "test QWK": st["qwk"], "note": note})
    if probs_v is not None:
        np.save(f"{OUT}/probs/{name}_val.npy", probs_v); np.save(f"{OUT}/probs/{name}_test.npy", probs_t)
    print(f"{name:32s} val macro-F1 {sv['macro_f1']:.4f} | test macro-F1 {st['macro_f1']:.4f} | test bal-acc {st['bal_acc']:.4f} | QWK {st['qwk']:.3f}")
'''
