"""Tests for scripts/adapt_utils.py (run from the repo root: pytest -q tests)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from adapt_utils import adjust, draw_labeled, em_prior, metrics  # noqa: E402


def make_shifted(n, target_prior, seed=0, sep=1.5):
    """Gaussian clusters; posteriors computed under a UNIFORM training prior, labels drawn from target_prior."""
    rng = np.random.default_rng(seed)
    centers = np.eye(4) * sep
    y = rng.choice(4, size=n, p=target_prior)
    x = centers[y] + rng.normal(size=(n, 4))
    logp = -0.5 * ((x[:, None, :] - centers[None]) ** 2).sum(2)  # uniform prior -> likelihood only
    P = np.exp(logp - logp.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True), y


def test_em_recovers_a_strong_prior_shift():
    target = np.array([0.7, 0.1, 0.1, 0.1])
    P, y = make_shifted(20000, target)
    est = em_prior(P, np.full(4, 0.25))
    assert np.abs(est - target).sum() < 0.05
    assert metrics(y, adjust(P, np.full(4, 0.25), est))["confusion"] is not None


def test_em_improves_accuracy_under_shift():
    target = np.array([0.8, 0.1, 0.05, 0.05])
    P, y = make_shifted(20000, target, seed=1)
    est = em_prior(P, np.full(4, 0.25))
    acc_raw = (P.argmax(1) == y).mean()
    acc_em = (adjust(P, np.full(4, 0.25), est).argmax(1) == y).mean()
    assert acc_em > acc_raw + 0.02


def test_em_is_identity_without_shift():
    P, y = make_shifted(20000, np.full(4, 0.25), seed=2)
    est = em_prior(P, np.full(4, 0.25))
    assert np.abs(est - 0.25).max() < 0.02


def test_floor_keeps_every_class_alive():
    P, _ = make_shifted(5000, np.array([0.97, 0.01, 0.01, 0.01]), seed=3)
    est = em_prior(P, np.full(4, 0.25), floor=0.01)
    assert est.min() >= 0.0099 and abs(est.sum() - 1) < 1e-9


def test_adjust_damp_zero_is_identity_and_rows_sum_to_one():
    P, _ = make_shifted(100, np.full(4, 0.25))
    q = adjust(P, np.full(4, 0.25), np.array([0.7, 0.1, 0.1, 0.1]), damp=0.0)
    assert np.allclose(q, P)
    q = adjust(P, np.full(4, 0.25), np.array([0.7, 0.1, 0.1, 0.1]), damp=0.5)
    assert np.allclose(q.sum(1), 1)


def test_draw_labeled():
    rng = np.random.default_rng(0)
    pool = np.arange(100, 200)
    s = draw_labeled(pool, 30, rng)
    assert len(s) == 30 and len(set(s)) == 30 and set(s) <= set(pool)
    assert len(draw_labeled(pool, 1000, rng)) == 100
    assert len(draw_labeled(pool, 0, rng)) == 0
