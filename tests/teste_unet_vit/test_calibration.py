import numpy as np
import pytest

from xbd.calibration import adjust_priors, class_priors, estimate_priors_em, fit_temperature, nll, softmax


def test_softmax_rows_sum_to_one():
    p = softmax(np.random.default_rng(0).normal(size=(10, 4)), T=2.0)
    assert np.allclose(p.sum(1), 1)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n = 6000
    y = rng.integers(0, 4, n)
    true_logits = rng.normal(size=(n, 4))
    true_logits[np.arange(n), y] += 1.5
    probs = softmax(true_logits)
    y = np.array([rng.choice(4, p=p) for p in probs])      # étiquettes tirées selon les probabilités : modèle calibré à T=1
    over = true_logits * 3.0                                  # même modèle rendu sur-confiant
    T = fit_temperature(over, y)
    assert 2.5 < T < 3.6 and nll(over, y, T) < nll(over, y, 1.0)


def test_em_recovers_shifted_priors():
    """Modèle génératif gaussien : le posterior sous priors uniformes est EXACTEMENT calibré, l'EM doit retrouver les priors du test."""
    rng = np.random.default_rng(1)
    mu = 1.5 * np.eye(4)
    true_pri = np.array([0.77, 0.09, 0.07, 0.07])
    n = 20000
    y = rng.choice(4, size=n, p=true_pri)
    x = mu[y] + rng.normal(size=(n, 4))
    probs = softmax(x @ mu.T - 0.5 * (mu ** 2).sum(1))      # log p(y|x) à une constante près, priors uniformes
    est = estimate_priors_em(probs, np.full(4, 0.25))
    assert np.abs(est - true_pri).max() < 0.03 and est.argmax() == 0


def test_adjust_priors_identity_and_normalisation():
    p = softmax(np.random.default_rng(2).normal(size=(5, 4)))
    pri = np.full(4, 0.25)
    assert np.allclose(adjust_priors(p, pri, pri), p)
    assert np.allclose(adjust_priors(p, pri, np.array([.7, .1, .1, .1])).sum(1), 1)
    assert class_priors(np.array([0, 0, 1, 3])).tolist() == [0.5, 0.25, 0.0, 0.25]
