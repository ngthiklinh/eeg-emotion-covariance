"""Does the covariance between channels see what per-channel DE cannot?

DE describes each electrode alone. Two signals whose channels carry identical
power but are mixed differently across channels are the same to DE and distinct
to a covariance -- the case this kill-test exists to detect on real data.
"""
import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "screen_covariance.py")


@pytest.fixture(scope="module")
def sc():
    spec = importlib.util.spec_from_file_location("screen_covariance", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mixed(correlated, n_ch=4, seed=0):
    """Four channels of band-limited noise, either independent or shared.

    Both cases are scaled to the same per-channel variance, so per-channel power
    -- all DE sees -- matches; only the cross-channel structure differs.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(800) / 200.0
    if correlated:
        base = rng.standard_normal(800)
        sig = np.stack([base + 0.3 * rng.standard_normal(800) for _ in range(n_ch)])
    else:
        sig = rng.standard_normal((n_ch, 800))
    sig = sig / sig.std(axis=1, keepdims=True)
    return sig + 0.01 * np.sin(2 * np.pi * 10 * t)[None, :]


def test_a_covariance_is_symmetric_positive_definite(sc):
    cov = sc.band_covariance(_mixed(True))
    assert cov.shape == (5, 4, 4)
    for c in cov:
        assert np.allclose(c, c.T)
        assert np.linalg.eigvalsh(c).min() > 0      # the shrinkage guarantees it


def test_the_tangent_vector_keeps_the_frobenius_norm(sc):
    """Off-diagonals carry sqrt(2), so |vec| is the log-matrix's Frobenius norm."""
    cov = sc.band_covariance(_mixed(True))
    vec = sc.tangent(cov)
    assert vec.shape == (5 * 4 * 5 // 2,)
    logs = []
    for c in cov:
        w, v = np.linalg.eigh(c)
        logs.append((v * np.log(w)) @ v.T)
    assert float(np.linalg.norm(vec)) == pytest.approx(
        float(np.linalg.norm(np.stack(logs))), rel=1e-5)


def test_an_identity_covariance_maps_to_zero(sc):
    vec = sc.tangent(np.stack([np.eye(4)] * 5))
    assert np.allclose(vec, 0.0)


def test_covariance_sees_a_difference_de_is_blind_to(sc):
    X_de, X_cov, y, subj = [], [], [], []
    for s in range(6):
        for i in range(40):
            label = i % 2
            win = _mixed(label == 1, seed=100 * s + i)
            X_de.append(sc.de_window(win).reshape(-1))
            X_cov.append(sc.tangent_window(win))
            y.append(label)
            subj.append(s)
    X_de, X_cov = np.array(X_de), np.array(X_cov)
    y, subj = np.array(y), np.array(subj)
    de = sc.loso_blockwise([X_de], y, subj, n_comp=8)[0]
    cov = sc.loso_blockwise([X_cov], y, subj, n_comp=8)[0]
    assert cov > de + 20.0


def test_the_diagonal_is_the_band_power_de_takes_the_log_of(sc):
    """So anything the covariance arm wins with has to come from off-diagonals."""
    win = _mixed(True, seed=7)
    cov = sc.band_covariance(win, shrinkage=0.0)
    de = sc.de_window(win)                       # (n_bands, n_ch), log2(100 * P)
    for b in range(5):
        # de_seed is log2(100 * P) of the same mean band power, so the diagonal
        # and DE differ by exactly that monotone map -- checked as an identity,
        # not as a correlation.
        assert np.allclose(np.log2(100.0 * np.diag(cov[b])), de[b], atol=1e-4)
