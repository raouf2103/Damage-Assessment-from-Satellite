"""Combinaison des embeddings avant/après (numpy pur : utilisable sans torch)."""
from __future__ import annotations

import numpy as np


def pair_features(e: np.ndarray) -> np.ndarray:
    """(N,2,F) -> (N, 4F) : [avant, après, |après-avant|, avant*après]."""
    a, b = e[:, 0].astype(np.float32), e[:, 1].astype(np.float32)
    return np.concatenate([a, b, np.abs(b - a), a * b], 1)
