"""wPLI must actually be blind to zero-lag mixing, or 3.2 fails by construction.

That is the whole reason the screen uses wPLI instead of PLV, so it is the
property worth pinning: a synthetic pair that shares one source at zero lag --
which is what volume conduction produces between nearby electrodes -- must NOT
look connected, while a pair with a genuine phase lag must.
"""
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

import screen_wpli as W  # noqa: E402
import verify_de as V  # noqa: E402


def _pair(lag_rad, n=V.WINDOW, freq=10.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / V.FS
    a = np.sin(2 * np.pi * freq * t)
    b = np.sin(2 * np.pi * freq * t + lag_rad)
    x = np.stack([a, b]) + rng.standard_normal((2, n)) * noise
    return x


def test_zero_lag_coupling_reads_as_no_connectivity():
    """Two electrodes seeing one source through volume conduction. PLV would
    call this maximal coupling; wPLI must not."""
    c = W.wpli(_pair(0.0))
    assert c[2, 0, 1] < 0.2, c[2, 0, 1]      # alpha band, the 10 Hz tone


def test_a_genuine_phase_lag_reads_as_connectivity():
    c = W.wpli(_pair(np.pi / 2))
    assert c[2, 0, 1] > 0.8, c[2, 0, 1]


def test_the_two_cases_are_far_apart():
    """Stated as a margin rather than two thresholds: the screen's verdict
    depends on this separation surviving real, noisy data."""
    lagged = W.wpli(_pair(np.pi / 2, noise=0.5))[2, 0, 1]
    zero = W.wpli(_pair(0.0, noise=0.5))[2, 0, 1]
    assert lagged - zero > 0.5, (lagged, zero)


def test_the_matrix_is_symmetric_with_a_zero_diagonal():
    c = W.wpli(np.random.default_rng(1).standard_normal((6, V.WINDOW)))
    assert c.shape == (5, 6, 6)
    for b in range(5):
        assert np.allclose(c[b], c[b].T, atol=1e-5)
        assert np.allclose(np.diag(c[b]), 0, atol=1e-5), "self-coupling has no lag"


def test_wpli_stays_in_the_unit_interval():
    c = W.wpli(np.random.default_rng(2).standard_normal((8, V.WINDOW)))
    assert c.min() >= -1e-6 and c.max() <= 1 + 1e-6


def test_the_anova_finds_a_planted_group_difference():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((350, 2, 40))
    y = np.repeat(np.arange(7), 50)
    x[y == 3, 0, 5] += 6.0                     # one band, one edge, one class
    _, p = W.f_oneway(x, y)
    assert p[0, 5] < 1e-6
    other = np.delete(p[0], 5)
    assert (other < 0.05 / 40).mean() < 0.1, "should not light up everywhere"


def test_the_anova_finds_nothing_when_labels_are_random():
    """The null the permutation test relies on."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((350, 2, 40))
    _, p = W.f_oneway(x, rng.permutation(np.repeat(np.arange(7), 50)))
    assert (p < 0.05 / 40).mean() < 0.05


def test_the_probe_de_matches_the_released_extraction():
    """The probe's DE arm must be the SAME feature the project runs on, or
    'connectivity beats DE' would be beating a strawman of our own making."""
    import extract_de as E

    rng = np.random.default_rng(5)
    sig = rng.standard_normal((62, V.WINDOW)) * 8
    mine = W.de_window(sig, nfft=V.WINDOW)              # (5, 62)
    theirs = E.de_features(sig, 1, V.WINDOW)[0]         # (5, 62)
    assert mine.shape == theirs.shape
    assert np.allclose(mine, theirs, atol=1e-4)


def test_the_probe_de_can_also_reproduce_the_truncated_release():
    rng = np.random.default_rng(6)
    sig = rng.standard_normal((62, V.WINDOW)) * 8
    assert np.allclose(W.de_window(sig, nfft=256),
                       V.de_seed_matlab(sig, 1)[0], atol=1e-4)


def test_blockwise_pca_keeps_a_small_informative_block_from_being_crowded_out():
    """The defect the blockwise probe fixes. A 20-dim block that carries the
    label, concatenated with a 600-dim block of pure noise under ONE shared
    PCA, loses its signal to the noise block's variance. With a budget per
    block it keeps it."""
    from screen_connectivity import loso

    rng = np.random.default_rng(20)
    n_per, n_sub = 60, 5
    subj = np.repeat(np.arange(n_sub), n_per)
    y = np.tile(np.repeat(np.arange(2), n_per // 2), n_sub)
    small = rng.standard_normal((len(y), 20)).astype(np.float32)
    small[y == 1, :3] += 1.2
    big = rng.standard_normal((len(y), 600)).astype(np.float32)

    shared, *_ = loso(np.hstack([small, big]), y, subj, n_comp=8, C=0.1)
    blockwise, *_ = W.loso_blockwise([small, big], y, subj, n_comp=8, C=0.1)
    alone, *_ = W.loso_blockwise([small], y, subj, n_comp=8, C=0.1)
    assert blockwise > shared + 10, (blockwise, shared)
    assert abs(blockwise - alone) < 8, "adding a noise block with its own budget costs little"


def test_blockwise_single_block_returns_the_loso_shape():
    rng = np.random.default_rng(21)
    subj = np.repeat(np.arange(3), 30)
    y = np.tile(np.repeat(np.arange(2), 15), 3)
    x = rng.standard_normal((90, 6))
    out = W.loso_blockwise([x], y, subj, n_comp=3)
    assert len(out) == 4 and set(out[3]) == {0, 1, 2}
    assert all(0.0 <= v <= 100.0 for v in out[3].values())
