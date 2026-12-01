"""PREREG A9, Part 2: the corr variant removes channel power."""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(HERE, "..", "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _win(seed=0, n_ch=6, n=800):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(n_ch, n_ch))
    return mix @ rng.normal(size=(n_ch, n))


def test_correlation_has_unit_diagonal_before_shrinkage():
    sc = _load("screen_covariance")
    c = sc.band_covariance(_win(), shrinkage=0.0, correlation=True)
    for band in c:
        assert np.allclose(np.diag(band), 1.0)


def test_correlation_ignores_channel_scale():
    sc = _load("screen_covariance")
    w = _win()
    w2 = w * np.array([1, 5, 0.2, 3, 1, 9])[:, None]
    a = sc.band_covariance(w, correlation=True)
    b = sc.band_covariance(w2, correlation=True)
    assert np.allclose(a, b)
    full_a = sc.band_covariance(w)
    full_b = sc.band_covariance(w2)
    assert not np.allclose(full_a, full_b)


def test_default_is_unchanged():
    sc = _load("screen_covariance")
    w = _win(1)
    assert np.array_equal(sc.band_covariance(w), sc.band_covariance(w, correlation=False))


def test_corr_is_a_variant_of_the_extractor():
    ec = _load("extract_cov")
    assert "corr" in ec.VARIANTS
    sig = _win(2, n=800 * 3)
    f_full = ec.cov_features(sig, 3, variant="full")
    f_corr = ec.cov_features(sig, 3, variant="corr")
    assert f_corr.shape == f_full.shape
    assert not np.allclose(f_corr, f_full)
