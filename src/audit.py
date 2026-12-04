"""Audit des étiquettes : repérage des exemples d'entraînement douteux (bruit d'étiquette), sans jamais toucher val/test."""
from __future__ import annotations

import numpy as np
import pandas as pd


def change_audit(df: pd.DataFrame, lo_q: float = 0.05, hi_q: float = 0.99) -> pd.Series:
    """Suspects selon le changement de pixels dans le bâtiment (colonne `chg`), par catastrophe :
    - classe major/destroyed avec un changement plus faible que le 5 % le plus bas des no-damage (rien n'a bougé) ;
    - classe no-damage avec un changement supérieur au 99e centile des no-damage (décalage d'image, ombre, nuage ?)."""
    sus = pd.Series(0, index=df.index, dtype=int)
    for _, g in df.groupby("disaster"):
        ref = g.loc[g["cls"] == 0, "chg"]
        if len(ref) < 30:
            continue
        lo, hi = ref.quantile(lo_q), ref.quantile(hi_q)
        sus.loc[g.index[(g["cls"] >= 2) & (g["chg"] < lo)]] = 1
        sus.loc[g.index[(g["cls"] == 0) & (g["chg"] > hi)]] = 1
    return sus


def confident_suspects(proba: np.ndarray, y: np.ndarray):
    """Version simplifiée du « confident learning » : proba = probabilités HORS-ÉCHANTILLON (validation croisée).
    Un exemple est suspect si une autre classe j dépasse son seuil de confiance moyen ET est plus probable que
    l'étiquette donnée. Retourne (masque booléen, classe alternative)."""
    n, k = proba.shape
    t = np.array([proba[y == c, c].mean() if (y == c).any() else 1.0 for c in range(k)])
    cand = proba >= t
    cand[np.arange(n), y] = False
    j = np.where(cand, proba, -1.0).argmax(1)
    flag = cand.any(1) & (proba[np.arange(n), j] > proba[np.arange(n), y])
    return flag, j
