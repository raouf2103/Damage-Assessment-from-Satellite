"""Frozen split protocols and training-set rebalancing.

Rules: never split by building (the `image` column is the group); rebalance the
TRAIN part only; validation and test keep their natural class distribution.
"""
import pandas as pd
from .config import CLASSES, LOEO_EVENTS, SEED


def usable(df):
    """Drop un-classified buildings and buildings touching the image border."""
    return df[df.subtype.isin(CLASSES) & ~df.border].reset_index(drop=True)


def protocol_a(df):
    """Official split: returns {'train': ..., 'test': ..., 'hold': ...}."""
    u = usable(df)
    return {s: u[u.split == s].reset_index(drop=True) for s in ["train", "test", "hold"]}


def protocol_b(df, test_event):
    """Leave-one-event-out among the three hurricanes (all official splits pooled)."""
    assert test_event in LOEO_EVENTS, f"test_event must be in {LOEO_EVENTS}"
    u = usable(df)
    train = u[u.event.isin(LOEO_EVENTS) & (u.event != test_event)]
    test = u[u.event == test_event]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _sample_by_event(g, n, seed):
    """Take n rows from g, spreading the quota evenly over events (water-filling)."""
    counts = g.event.value_counts().sort_values()
    remaining, k, parts = n, len(counts), []
    for ev, c in counts.items():
        q = min(c, remaining // k)
        parts.append(g[g.event == ev].sample(q, random_state=seed))
        remaining -= q
        k -= 1
    return pd.concat(parts)


def balance(train, seed=SEED, n_per_class=None):
    """Equal class sizes (default = size of the smallest class), spread over events."""
    n = n_per_class or int(train.subtype.value_counts().min())
    out = pd.concat([_sample_by_event(train[train.subtype == c], n, seed) for c in CLASSES])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)
