"""The DE recomputation must be able to be WRONG.

A comparison script that agrees with everything proves nothing.  These tests
pin the two properties that make its verdict worth reading: it recovers a known
answer exactly, and its two candidate extractions are genuinely different
operators, so "they both match" would be real evidence rather than a tautology.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import verify_de as V  # noqa: E402


def test_the_gaussian_entropy_is_the_textbook_formula():
    assert V.de_from_variance(np.array([1.0]))[0] == pytest.approx(
        0.5 * math.log(2 * math.pi * math.e))
    # Doubling the variance adds exactly half a nat.
    a, b = V.de_from_variance(np.array([1.0, 2.0]))
    assert b - a == pytest.approx(0.5 * math.log(2.0))


def test_windows_drop_the_tail_that_cannot_fill_one():
    """12200 samples give 15 windows and 200 leftover -- the released de_1 has
    exactly 15 rows, so the extractor must floor rather than pad."""
    sig = np.arange(62 * 12200, dtype=float).reshape(62, 12200)
    w = V.windows(sig, 15)
    assert w.shape == (15, 62, V.WINDOW)
    assert w[0, 0, 0] == sig[0, 0]
    assert w[14, 0, -1] == sig[0, 15 * V.WINDOW - 1]


def test_a_pure_tone_lands_in_its_own_band_and_not_the_others():
    """A 10 Hz sine is alpha (8-14). If the band edges or the filter were wrong
    the energy would leak, and every later comparison would be meaningless."""
    t = np.arange(4 * V.WINDOW) / V.FS
    sig = np.sin(2 * math.pi * 10 * t)[None, :].repeat(2, axis=0)
    de = V.de_butter(sig, 4)                      # (4, 5, 2)
    alpha = de[:, 2, :].mean()
    others = [de[:, b, :].mean() for b in (0, 1, 3, 4)]
    assert all(alpha > o + 2.0 for o in others), (alpha, others)


def test_the_two_extractions_are_not_the_same_operator():
    """If Butterworth and STFT agreed by construction, running both would add
    no information and 'both match the release' would be vacuous."""
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((8, 4 * V.WINDOW))
    a, b = V.de_butter(sig, 4), V.de_stft(sig, 4)
    assert a.shape == b.shape == (4, 5, 8)
    assert not np.allclose(a, b, atol=0.05)


def test_the_comparison_recovers_a_known_answer_exactly(capsys):
    rng = np.random.default_rng(1)
    sig = rng.standard_normal((62, 15 * V.WINDOW + 200)) * 10
    known = V.de_butter(sig, 15)
    V.agreement(known, V.de_butter(sig, 15), "self")
    line = capsys.readouterr().out
    assert "r=+1.000000" in line and "a = 1.0000*b + +0.0000" in line


def test_the_comparison_reports_disagreement_when_there_is_some(capsys):
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal(500), rng.standard_normal(500)
    V.agreement(a, b, "unrelated")
    line = capsys.readouterr().out
    r = float(line.split("r=")[1].split()[0])
    assert abs(r) < 0.2, line


def test_the_three_stft_readings_are_three_different_operators():
    """The paper asks for a 256-point transform of a 4 s (800-sample) window.
    Those cannot both hold, and the two readings of how they meet -- MATLAB's
    truncation of the 800-sample product, or an honest 256-sample window -- give
    different numbers.  If they did not, running all three would settle nothing.
    """
    rng = np.random.default_rng(3)
    sig = rng.standard_normal((6, 4 * V.WINDOW))
    full = V.de_stft(sig, 4)
    trunc = V.de_stft(sig, 4, V.NFFT_PAPER, "full")
    short = V.de_stft(sig, 4, V.NFFT_PAPER, "short")
    assert full.shape == trunc.shape == short.shape == (4, 5, 6)
    for a, b, name in ((full, trunc, "full/trunc"), (full, short, "full/short"),
                       (trunc, short, "trunc/short")):
        assert not np.allclose(a, b, atol=0.05), name


def test_truncation_only_sees_the_first_256_samples():
    """The consequence of MATLAB's fft(x, 256) on an 800-sample window, made
    explicit: changing the discarded tail must not change the answer."""
    rng = np.random.default_rng(4)
    sig = rng.standard_normal((3, V.WINDOW))
    other = sig.copy()
    other[:, V.NFFT_PAPER:] = rng.standard_normal((3, V.WINDOW - V.NFFT_PAPER)) * 50
    assert np.allclose(V.de_stft(sig, 1, V.NFFT_PAPER, "full"),
                       V.de_stft(other, 1, V.NFFT_PAPER, "full"))
    # The full-window transform must NOT have that property.
    assert not np.allclose(V.de_stft(sig, 1), V.de_stft(other, 1))


def test_gamma_stops_at_49_not_50():
    """Section IV-B1 gives gamma as 31-49 Hz."""
    assert V.BANDS[4] == (31, 49)


def test_per_band_reporting_survives_a_per_band_offset():
    """The reason per-band reporting exists: summing power where the authors
    averaged offsets each band by a different constant, which destroys the
    POOLED correlation while every band individually stays perfect."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((10, 5, 62)) * 3
    b = a.copy()
    for i, off in enumerate((0.0, 40.0, 80.0, 120.0, 160.0)):
        b[:, i, :] += off
    pooled, _, _ = V._r(a, b)
    per = [V._r(a[:, i, :], b[:, i, :])[0] for i in range(5)]
    assert pooled < 0.5, pooled
    assert all(p == pytest.approx(1.0) for p in per), per


def test_the_seed_convention_is_log2_of_a_hundred_times_power():
    """Step A recovers de_ = log2(100 * psd) exactly, which is NOT the paper's
    equation (14).  Both are affine in log(power), so a correlation cannot tell
    them apart -- the offset is what identifies the convention."""
    p = np.array([1.0, 2.0, 10.0])
    assert V.de_seed(p)[0] == pytest.approx(math.log2(100.0))
    # Doubling the power adds exactly one bit.
    assert V.de_seed(p)[1] - V.de_seed(p)[0] == pytest.approx(1.0)
    # Affine in log-power, hence perfectly correlated with equation (14).
    r, _, _ = V._r(V.de_seed(p), V.de_from_variance(p))
    assert r == pytest.approx(1.0)


def test_the_matlab_port_puts_delta_on_the_dc_bin():
    """fix(1/200*256) = 1 as a MATLAB 1-based index is the DC bin, and delta
    has only ~5 bins at 0.78 Hz resolution -- so this one convention decides
    the low band while leaving gamma's ~24 bins essentially untouched."""
    nfft = V.NFFT_PAPER
    lo_i = int(1 / V.FS * nfft)
    hi_i = int(4 / V.FS * nfft)
    assert (lo_i, hi_i) == (1, 5)
    assert lo_i - 1 == 0, "delta must start at the DC bin"
    assert hi_i - (lo_i - 1) == 5, "delta spans 5 bins"
    g0, g1 = int(31 / V.FS * nfft), int(49 / V.FS * nfft)
    assert g1 - (g0 - 1) == 24, "gamma spans 24 bins"


def test_matlab_hanning_has_no_zero_endpoints():
    w = V.matlab_hanning(800)
    assert w.shape == (800,)
    assert w[0] > 0 and w[-1] > 0
    assert not np.allclose(w, np.hanning(800))


def test_the_matlab_port_is_its_own_operator():
    rng = np.random.default_rng(6)
    sig = rng.standard_normal((5, 3 * V.WINDOW))
    port = V.de_seed_matlab(sig, 3)
    assert port.shape == (3, 5, 5)
    assert np.isfinite(port).all()
    assert not np.allclose(port, V.de_stft(sig, 3, V.NFFT_PAPER, "full"), atol=0.05)


def test_the_matlab_port_ignores_the_discarded_tail():
    rng = np.random.default_rng(7)
    sig = rng.standard_normal((3, V.WINDOW))
    other = sig.copy()
    other[:, V.NFFT_PAPER:] = rng.standard_normal((3, V.WINDOW - V.NFFT_PAPER)) * 50
    assert np.allclose(V.de_seed_matlab(sig, 1), V.de_seed_matlab(other, 1))
