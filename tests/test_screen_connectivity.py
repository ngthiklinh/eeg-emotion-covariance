"""The connectivity screen's numerical core.

Every architecture tried so far reads the same 310 numbers per window and all
land at ~30 %.  Co-variation is different in kind -- "do A and B move together"
is not present in any single window -- so before building anything, measure
whether it separates emotions at all.  This tests the measurement itself.
"""
import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "screen_connectivity.py")


@pytest.fixture(scope="module")
def sc():
    spec = importlib.util.spec_from_file_location("screen_connectivity", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_self_correlation_matches_numpy(sc):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, 8))
    assert np.allclose(sc._corr(a), np.corrcoef(a.T), atol=1e-9)


def test_cross_correlation_matches_numpy(sc):
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(64, 5)), rng.normal(size=(64, 3))
    ref = np.array([[np.corrcoef(a[:, i], b[:, j])[0, 1] for j in range(3)]
                    for i in range(5)])
    assert np.allclose(sc._corr(a, b), ref, atol=1e-9)


def test_a_flat_channel_gives_zero_not_nan(sc):
    """numpy.corrcoef returns NaN for a constant column. A channel that never
    varies has no co-variation with anything -- that is information, and NaN
    would poison every downstream matrix it touches."""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(40, 4))
    a[:, 2] = 3.0
    C = sc._corr(a)
    assert np.isfinite(C).all()
    assert np.allclose(C[2], 0.0) and np.allclose(C[:, 2], 0.0)


def test_correlation_is_scale_and_shift_invariant(sc):
    """This is why co-variation is attractive cross-subject: an amplitude
    difference between people cannot change it."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(50, 6))
    scaled = a * rng.uniform(0.5, 5.0, size=(1, 6)) + rng.normal(size=(1, 6)) * 10
    assert np.allclose(sc._corr(a), sc._corr(scaled), atol=1e-9)


def test_perfectly_coupled_channels_read_one(sc):
    t = np.linspace(0, 8, 60)
    a = np.stack([np.sin(t), 2 * np.sin(t) + 1, np.cos(t)], axis=1)
    C = sc._corr(a)
    assert C[0, 1] == pytest.approx(1.0, abs=1e-9)
    assert abs(C[0, 2]) < 0.5


def test_loso_recovers_a_separable_signal(sc):
    """Subject-specific offsets on top of a shared class signal: the screen must
    find the class signal, not the subject offset."""
    rng = np.random.default_rng(4)
    X, y, subj = [], [], []
    centres = rng.normal(size=(7, 12)) * 3
    for s in range(1, 6):
        off = rng.normal(size=(1, 12)) * 2
        for cls in range(7):
            X.append(centres[cls] + off + rng.normal(size=(8, 12)) * 0.4)
            y.extend([cls] * 8)
            subj.extend([s] * 8)
    acc, sd, n = sc.loso(np.vstack(X), np.array(y), np.array(subj), n_comp=8)
    assert n == 5
    assert acc > 60.0, acc


def test_loso_reports_chance_on_noise(sc):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(5 * 7 * 8, 12))
    y = np.tile(np.repeat(np.arange(7), 8), 5)
    subj = np.repeat(np.arange(1, 6), 56)
    acc, sd, n = sc.loso(X, y, subj, n_comp=8)
    assert acc < 30.0, acc


# ---------------------------------------------------------------- torch backend

def _toy(n_subj=6, per_subj=40, dim=50, seed=0, signal=1.2):
    """Subjects with a shared class signal plus a per-subject offset, which is
    the structure LOSO exists to be hard on.  ``signal`` sets the difficulty:
    a backend comparison run at 100 % accuracy proves nothing, because every
    implementation, right or wrong, gets an easy problem right."""
    rng = np.random.default_rng(seed)
    proto = rng.normal(size=(7, dim)) * signal
    X, y, subj = [], [], []
    for s in range(1, n_subj + 1):
        shift = rng.normal(size=(1, dim)) * 2.0
        lab = rng.integers(0, 7, per_subj)
        X.append(proto[lab] + shift + rng.normal(size=(per_subj, dim)))
        y.append(lab)
        subj.append(np.full(per_subj, s))
    return np.vstack(X), np.concatenate(y), np.concatenate(subj)


def test_torch_backend_reproduces_sklearn_in_the_hard_regime(sc):
    """The real task sits near 30 %, and that is where a wrong L2 constant
    actually changes the answer -- at 94 % both a right and a wrong penalty
    score the same. So compare where it matters."""
    pytest.importorskip("torch")
    X, y, subj = _toy(n_subj=8, per_subj=60, dim=200, seed=11, signal=0.22)
    ref = sc.loso(X, y, subj, n_comp=24)[0]
    tor = sc.loso(X, y, subj, n_comp=24, device="torch-cpu")[0]
    assert 14.29 < ref < 70.0, f"fixture is not discriminative: {ref:.2f}%"
    assert tor == pytest.approx(ref, abs=2.0), f"sklearn {ref:.2f} vs torch {tor:.2f}"


def test_torch_backend_reproduces_sklearn(sc):
    """The GPU path answers the same question or it is worthless. A wrong L2
    constant or a mis-mapped label set would still run fast and still print a
    plausible percentage -- only agreement with the reference catches that."""
    pytest.importorskip("torch")
    X, y, subj = _toy()
    ref = sc.loso(X, y, subj, n_comp=24)[0]                      # sklearn
    tor = sc.loso(X, y, subj, n_comp=24, device="torch-cpu")[0]  # same fold, torch
    assert tor == pytest.approx(ref, abs=1.0), f"sklearn {ref:.2f} vs torch {tor:.2f}"


def test_torch_fold_matches_sklearn_fold_predictions(sc):
    """Tighter than the mean: the two backends should mostly agree per sample."""
    pytest.importorskip("torch")
    X, y, subj = _toy(seed=3)
    tr, te = subj != 1, subj == 1
    a = sc._fold_sklearn(X[tr], y[tr], X[te], 24, 0, 0.1)
    b = sc._fold_torch(X[tr], y[tr], X[te], 24, 0, 0.1, "torch-cpu")
    agree = (a == b).mean()
    assert agree > 0.9, f"backends disagree on {100 * (1 - agree):.0f}% of samples"


def test_torch_fold_never_sees_the_test_subject(sc):
    """Scaling and PCA must be fit on train only. Corrupting the test rows must
    not change the fitted model, only the predictions for those rows."""
    pytest.importorskip("torch")
    X, y, subj = _toy(seed=5)
    tr, te = subj != 1, subj == 1
    base = sc._fold_torch(X[tr], y[tr], X[te][:5], 24, 0, 0.1, "torch-cpu")
    X2 = X.copy()
    X2[te] = X2[te] * 1000.0                       # only the untouched rows
    X2[np.where(te)[0][:5]] = X[te][:5]            # keep the 5 we predict
    after = sc._fold_torch(X2[tr], y[tr], X2[te][:5], 24, 0, 0.1, "torch-cpu")
    assert (base == after).all()


def test_progress_does_not_emit_carriage_returns_into_a_log(sc, capsys):
    """capsys makes stdout a non-tty, which is what a nohup log looks like.
    Carriage returns there produce one unreadable multi-megabyte line, and a
    detached run is exactly when progress output has to be readable."""
    X, y, subj = _toy(n_subj=6, per_subj=30, dim=20, seed=2)
    sc.loso(X, y, subj, n_comp=8, progress=True)
    out = capsys.readouterr().out
    assert "\r" not in out, "carriage return reached a non-tty stream"
    assert "fold" in out, "progress vanished entirely instead of adapting"
    assert out.count("\n") < 10, f"too chatty for a log: {out.count(chr(10))} lines"
