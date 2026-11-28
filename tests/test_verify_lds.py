"""The smoother must span a real family, or scanning it proves nothing.

If every noise ratio behaved the same, "one of them matched the release" would
say nothing about what the authors ran.  These tests pin the two limits and the
monotone behaviour between them, so a match in the middle is informative.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import verify_lds as L  # noqa: E402


def test_a_huge_noise_ratio_returns_the_input():
    """Process noise swamping observation noise means 'trust every sample'."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal((40, 6))
    assert np.allclose(L.lds_smooth(z, 1e9), z, atol=1e-4)


def test_a_tiny_noise_ratio_returns_a_flat_line():
    """No process noise means one constant state, so the smoother collapses to
    a single value per series."""
    rng = np.random.default_rng(1)
    z = rng.standard_normal((40, 6)) + np.arange(6)
    out = L.lds_smooth(z, 1e-12)
    assert np.allclose(out, out[0], atol=1e-3)
    assert np.allclose(out[0], z.mean(axis=0), atol=0.2)


def test_smoothing_reduces_step_to_step_variation_monotonically():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((200, 4))
    rough = [np.abs(np.diff(L.lds_smooth(z, q), axis=0)).mean()
             for q in (1e-4, 1e-2, 1.0, 1e2)]
    assert rough == sorted(rough), rough


def test_it_recovers_a_smooth_signal_hidden_in_noise():
    """The property the step is FOR: a slowly varying state under white noise
    should come back closer to the truth than the raw observations are."""
    rng = np.random.default_rng(3)
    t = np.arange(300)
    truth = np.sin(t / 40.0)[:, None]
    z = truth + rng.standard_normal((300, 1)) * 0.8
    out = L.lds_smooth(z, 1e-3)
    assert np.abs(out - truth).mean() < np.abs(z - truth).mean() / 2


def test_each_series_is_smoothed_independently():
    """310 features share the time axis but not their dynamics; mixing them
    would leak one channel's noise into another's estimate."""
    rng = np.random.default_rng(4)
    z = rng.standard_normal((50, 3))
    both = L.lds_smooth(z, 0.01)
    for i in range(3):
        alone = L.lds_smooth(z[:, i:i + 1], 0.01)
        assert np.allclose(both[:, i:i + 1], alone)


def test_a_single_window_clip_survives():
    """Clips run 13-87 windows; a one-row clip must not index past the end."""
    assert L.lds_smooth(np.zeros((1, 5)), 0.01).shape == (1, 5)


def test_the_scan_orders_by_agreement_and_reports_the_runner_up():
    rng = np.random.default_rng(5)
    z = rng.standard_normal((60, 4))
    target = L.lds_smooth(z, 1e-2)
    rows = L.scan(z, target, [1e-6, 1e-2, 1e2])
    assert rows[0][2] == pytest.approx(1e-2)
    assert rows[0][0] > rows[1][0]
    assert rows[0][1] < 1e-9        # exact recovery of a known ratio


def test_the_first_step_flag_changes_only_the_head_of_the_series():
    """The reason it is a flag and not a guess: it is a real difference, and it
    is concentrated where a short clip can least afford it."""
    rng = np.random.default_rng(6)
    z = rng.standard_normal((120, 3))
    a = L.lds_smooth(z, 1e-3, 1.0, True)
    b = L.lds_smooth(z, 1e-3, 1.0, False)
    assert not np.allclose(a, b)
    head = np.abs(a[:5] - b[:5]).max()
    tail = np.abs(a[-5:] - b[-5:]).max()
    assert head > tail


def test_v0_changes_the_result_so_scanning_it_is_not_a_no_op():
    rng = np.random.default_rng(7)
    z = rng.standard_normal((40, 3))
    assert not np.allclose(L.lds_smooth(z, 1e-3, 0.001),
                           L.lds_smooth(z, 1e-3, 100.0))


def test_refine_recovers_a_known_initialisation():
    rng = np.random.default_rng(8)
    z = rng.standard_normal((60, 4))
    target = L.lds_smooth(z, 1e-3, 0.1, False)
    best = L.refine(z, target, 1e-3, [None, 0.01, 0.1, 1.0], 1)[0]
    assert best[2] == "0.1" and best[3] is False
    assert best[1] < 1e-9
