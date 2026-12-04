"""Géométrie partagée entre l'extraction d'entraînement et l'inférence : un seul cadrage de vignette."""
from __future__ import annotations

import cv2
import numpy as np


def crop_building(img: np.ndarray, box, size: int = 128, pad: float = 0.5, min_side: int = 24) -> np.ndarray:
    """Vignette carrée centrée sur un bâtiment (boîte x0, y0, x1, y1), avec marge de contexte.

    Côté = max(largeur, hauteur) * (1 + 2*pad). Les bords de l'image sont répliqués. Résultat : size x size x 3.
    L'entraînement (polygones) et l'inférence (composantes du U-Net) DOIVENT utiliser cette même fonction.
    """
    x0, y0, x1, y1 = (float(v) for v in box)
    side = max(float(min_side), max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad))
    side = int(min(round(side), min(img.shape[:2])))
    patch = cv2.getRectSubPix(np.ascontiguousarray(img), (side, side), ((x0 + x1) / 2.0, (y0 + y1) / 2.0))
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
