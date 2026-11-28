"""Does a finer spectrum see what five DE bands blur?

DE collapses 8-14 Hz into one alpha number. Two signals with the same alpha
power but different peak frequencies are identical to DE and distinct to a
1-Hz spectrum -- the case the kill-test exists to detect on real data.
"""
import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "screen_spectrum.py")


@pytest.fixture(scope="module")
def ss():
    spec = importlib.util.spec_from_file_location("screen_spectrum", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sine(freq, n_ch=4, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    t = np.arange(800) / 200.0
    return np.sin(2 * np.pi * freq * t)[None, :] * np.ones((n_ch, 1)) \
        + noise * rng.standard_normal((n_ch, 800))


def test_a_sine_lands_in_its_1hz_bin(ss):
    spec = ss.fine_spectrum(_sine(10.5, noise=0.01))
    assert spec.shape == (4, 48)
    assert int(np.argmax(spec[0])) == 9          # bins start at 1 Hz: 10-11 Hz is index 9


def test_the_fine_spectrum_sees_what_five_bands_blur(ss):
    """9 Hz and 13 Hz both sit inside DE's alpha band."""
    X_de, X_fine, y, subj = [], [], [], []
    for s in range(6):
        for i in range(40):
            label = i % 2
            win = _sine(9.0 if label == 0 else 13.0, seed=100 * s + i)
            X_de.append(ss.de_window(win).reshape(-1))
            X_fine.append(ss.fine_spectrum(win).reshape(-1))
            y.append(label)
            subj.append(s)
    X_de, X_fine = np.array(X_de), np.array(X_fine)
    y, subj = np.array(y), np.array(subj)
    de = ss.loso_blockwise([X_de], y, subj, n_comp=8)[0]
    fine = ss.loso_blockwise([X_fine], y, subj, n_comp=8)[0]
    assert fine > de + 20.0


def test_a_comparison_on_different_windows_is_refused(ss):
    D = np.zeros((10, 5, 62), dtype=np.float32)
    y, subj = np.arange(10) % 7, np.repeat(np.arange(2), 5)
    assert ss.same_windows(D, y, subj, D.copy(), y.copy(), subj.copy())
    assert not ss.same_windows(D, y, subj, D + 1.0, y, subj)
    assert not ss.same_windows(D, y, subj, D, (y + 1) % 7, subj)
