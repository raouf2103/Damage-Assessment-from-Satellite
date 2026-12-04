import numpy as np
import pytest

from xbd.metrics import (bootstrap_ci, confusion, expected_calibration_error, macro_f1_from_cm, paired_bootstrap,
                         risk_coverage, scores, selective_table)


def test_perfect_predictions():
    y = np.repeat(np.arange(4), 25)
    s = scores(y, y)
    assert s["macro_f1"] == pytest.approx(1.0) and s["balanced_acc"] == pytest.approx(1.0) and s["qwk"] == pytest.approx(1.0)


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
    assert macro_f1_from_cm(confusion(y, p)) == pytest.approx(f1_score(y, p, average="macro"))


def test_balanced_f1_is_prior_invariant():
    """Dupliquer une classe ne change pas le macro-F1 « balanced » (équivaut à des priors uniformes)."""
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(4), 200)
    p = np.where(rng.random(800) < 0.7, y, rng.integers(0, 4, 800))
    base = macro_f1_from_cm(confusion(y, p), balanced=True)
    keep = np.concatenate([np.arange(800), np.where(y == 0)[0], np.where(y == 0)[0]])  # classe 0 x3
    assert macro_f1_from_cm(confusion(y[keep], p[keep]), balanced=True) == pytest.approx(base)
    assert macro_f1_from_cm(confusion(y[keep], p[keep])) != pytest.approx(macro_f1_from_cm(confusion(y, p)))


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 4, 600)
    p = np.where(rng.random(600) < 0.6, y, rng.integers(0, 4, 600))
    lo, hi = bootstrap_ci(y, p, n=300)
    assert lo < macro_f1_from_cm(confusion(y, p)) < hi


def test_paired_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 1000)
    good = np.where(rng.random(1000) < 0.9, y, rng.integers(0, 4, 1000))
    bad = np.where(rng.random(1000) < 0.4, y, rng.integers(0, 4, 1000))
    r = paired_bootstrap(y, good, bad, n=300)
    assert r["diff"] > 0.2 and r["ci95"][0] > 0 and r["p_value"] < 0.05
    same = paired_bootstrap(y, good, good, n=100)
    assert same["diff"] == 0 and same["p_value"] == 1.0


def test_ece_perfectly_calibrated_and_overconfident():
    y = np.array([0, 0, 0, 0])
    assert expected_calibration_error(np.array([[1.0, 0, 0, 0]] * 4), y) == pytest.approx(0.0)
    wrong = np.array([[0.0, 1.0, 0, 0]] * 4)
    assert expected_calibration_error(wrong, y) == pytest.approx(1.0)


def test_risk_coverage_monotone_for_informative_confidence():
    rng = np.random.default_rng(4)
    n = 2000
    y = rng.integers(0, 4, n)
    correct = rng.random(n) < 0.7
    conf = np.where(correct, rng.uniform(0.6, 1.0, n), rng.uniform(0.25, 0.6, n))
    probs = np.full((n, 4), 0.0)
    pred = np.where(correct, y, (y + 1) % 4)
    for i in range(n):
        probs[i] = (1 - conf[i]) / 3
        probs[i, pred[i]] = conf[i]
    cov, risk, aurc = risk_coverage(probs, y)
    assert risk[int(0.3 * n)] < risk[-1] and 0 < aurc < 1
    rows = selective_table(probs, y)
    assert rows[0]["couverture"] == 1.0 and rows[-1]["accuracy"] > rows[0]["accuracy"]
