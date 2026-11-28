"""The nonlinear probe D1 did not have.

D1 found wPLI edges add nothing to DE under a LINEAR probe, and recorded that
limitation itself. The MLP probe changes only the classifier; the windows, the
per-block PCA and the LOSO split are D1's own.
"""
import importlib.util
import inspect
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "screen_wpli.py")


@pytest.fixture(scope="module")
def sw():
    spec = importlib.util.spec_from_file_location("screen_wpli", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _xor(n_subj=6, per=150, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n_subj * per, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    subj = np.repeat(np.arange(n_subj), per)
    return X, y, subj


def test_the_default_probe_is_still_d1s_logistic_regression(sw):
    assert inspect.signature(sw.loso_blockwise).parameters["model"].default == "logistic"


def test_the_mlp_sees_an_interaction_a_linear_probe_cannot(sw):
    """Label = sign of x1*x2: no linear boundary separates it."""
    X, y, subj = _xor()
    lin = sw.loso_blockwise([X], y, subj, n_comp=2, model="logistic")[0]
    mlp = sw.loso_blockwise([X], y, subj, n_comp=2, model="mlp")[0]
    assert lin < 65.0
    assert mlp > lin + 15.0


def test_an_unknown_probe_is_refused(sw):
    X, y, subj = _xor(n_subj=3, per=20)
    with pytest.raises(ValueError, match="probe model"):
        sw.loso_blockwise([X], y, subj, n_comp=2, model="forest")
