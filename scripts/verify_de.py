"""Can we recompute the released DE features from the preprocessed signal?  No GPU.

The whole project runs on ``de_LDS`` -- 310 numbers per 4 s window that we have
never produced ourselves.  Every architectural idea left on the table (CLISA
spatial unmixing, different band edges, different window lengths, honest
connectivity) needs the feature pipeline in our hands, and owning it starts with
reproducing what is already published.

Two steps, cheapest first:

A. ``psd_{clip}`` and ``de_{clip}`` are both in the released file. Under the
   Gaussian assumption DE = 0.5*log(2*pi*e*sigma^2), so the two arrays should be
   a fixed transform of each other. This needs no raw signal and no filter
   choices of ours -- it says what DE means in THEIR pipeline.

B. Recompute DE from EEG_Preprocessed and compare against ``de_{clip}``, under
   the two standard extractions. Neither is asserted to be right; the numbers
   say which one they used, or that neither is.
"""
import argparse
import math
import os
import sys

import numpy as np
import scipy.io
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

#: The paper's five bands, in Hz -- section IV-B1 verbatim: delta 1-4, theta
#: 4-8, alpha 8-14, beta 14-31, gamma 31-49.  Gamma stops at 49, not 50.
BANDS = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 49))
FS = 200
WINDOW = 4 * FS          # 4 s, non-overlapping, matching de_{clip}'s length
#: Section IV-B1 says "a 256-point Short-Time Fourier Transform with a
#: non-overlapping Hanning window of 4 seconds".  Those two do not fit: 4 s at
#: 200 Hz is 800 samples, and MATLAB's fft(x, 256) TRUNCATES an 800-sample x to
#: its first 256.  If the released features were made that way, they describe
#: the first 1.28 s of each 4 s window and discard the rest.  Stated as a
#: hypothesis with a test, not as a claim: the variants below let the numbers
#: settle it.
NFFT_PAPER = 256


def de_from_variance(var):
    """Differential entropy of a Gaussian -- the paper's equation (14).

    Step A shows this is NOT what the released de_ arrays contain: they are
    log2(100 * psd), the formula in the SEED lineage's MATLAB code.  The two are
    affine in log(var) and so are monotonically equivalent -- and, importantly,
    a correlation cannot tell them apart.  Kept here because it is what the
    paper states; :func:`de_seed` is what the data does.
    """
    return 0.5 * np.log(2 * math.pi * math.e * np.maximum(var, 1e-30))


def de_seed(power):
    """``log2(100 * P)`` -- the relation step A recovers exactly (r = 1.000000,
    offset log2(100) = 6.643856)."""
    return np.log2(100.0 * np.maximum(power, 1e-30))


def windows(sig, n_win, window=WINDOW):
    """``(62, T) -> (n_win, 62, window)``, dropping the tail that does not fill
    a window -- 12200 samples give 15 windows and 200 leftover samples.

    ``window`` defaults to the release's 800 samples. A longer one is not a
    tuning knob: it changes what a row of the results means, because the unit
    being classified is no longer the unit the benchmark classifies."""
    return np.stack([sig[:, i * window:(i + 1) * window] for i in range(n_win)])


def de_butter(sig, n_win):
    """Zero-phase Butterworth band-pass, then the variance in each window."""
    out = np.empty((n_win, len(BANDS), sig.shape[0]))
    for b, (lo, hi) in enumerate(BANDS):
        sos = butter(4, (lo, hi), btype="bandpass", fs=FS, output="sos")
        filt = sosfiltfilt(sos, sig, axis=1)
        w = windows(filt, n_win)                       # (n_win, 62, WINDOW)
        out[:, b, :] = de_from_variance(w.var(axis=2))
    return out


def de_stft(sig, n_win, nfft=None, taper="full"):
    """Hann-windowed FFT per window, band power averaged over that band's bins.

    ``nfft=None`` transforms the whole 800-sample window.  ``nfft=256`` follows
    the paper's stated transform length, and ``taper`` picks between the two
    readings of how an 800-sample window meets a 256-point FFT:

    ``full``   Hann of 800, product truncated to 256 -- what MATLAB's
               ``fft(x .* hanning(800), 256)`` actually computes.  The effective
               taper is then only the RISING third of a Hann window.
    ``short``  Hann of 256 over the first 256 samples -- the reading where the
               window and the transform agree with each other.

    They are different operators and give different numbers, which is the point:
    whichever matches the release is the one the authors ran.
    """
    w = windows(sig, n_win)                            # (n_win, 62, WINDOW)
    if nfft is None:
        han = np.hanning(WINDOW)
        seg = w * han
        n = WINDOW
    elif taper == "full":
        seg = (w * np.hanning(WINDOW))[:, :, :nfft]
        han = np.hanning(WINDOW)[:nfft]
        n = nfft
    else:
        han = np.hanning(nfft)
        seg = w[:, :, :nfft] * han
        n = nfft
    spec = np.fft.rfft(seg, n=n, axis=2)
    # Power spectral density, normalised so it estimates variance per Hz.
    psd = (np.abs(spec) ** 2) / (FS * (han ** 2).sum())
    psd[..., 1:-1] *= 2                                # one-sided
    freq = np.fft.rfftfreq(n, 1 / FS)
    out = np.empty((n_win, len(BANDS), sig.shape[0]))
    for b, (lo, hi) in enumerate(BANDS):
        sel = (freq >= lo) & (freq <= hi)
        out[:, b, :] = de_from_variance(psd[:, :, sel].mean(axis=2))
    return out


def _r(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan"), float("nan")
    slope, offset = np.polyfit(b, a, 1)
    return float(np.corrcoef(a, b)[0, 1]), float(slope), float(offset)


def matlab_hanning(n):
    """MATLAB's ``hanning(n)``, which is numpy's ``hanning(n + 2)`` interior.

    numpy's ``np.hanning`` puts a zero at each end (MATLAB calls that ``hann``).
    The difference is small at n=800 but this is a literal port, so it matters
    for the same reason the band indices do: the goal is bit-level agreement,
    not approximate agreement.
    """
    return np.hanning(n + 2)[1:-1]


def de_seed_matlab(sig, n_win, nfft=NFFT_PAPER):
    """Literal port of the SEED lineage's ``DE_PSD.m``.

    Three details that the earlier variants each got wrong, and that between
    them explain why agreement fell off toward the low bands:

    1. ``fft(Hdata, 256)`` on an 800-sample Hann product truncates to the first
       256 samples -- already captured by ``de_stft(..., taper='full')``.
    2. Band edges are ``fix(f / fs * N)`` used as MATLAB 1-based indices, so
       delta starts at ``magFFTdata(1)`` -- the DC bin.  With 0.78 Hz bins,
       delta has ~5 of them and gamma ~24, which is exactly why a one-bin
       convention error shows up at 1-4 Hz and vanishes at 31-49 Hz.
    3. The band value is the MEAN of |FFT|^2 over those bins, with no
       per-Hz or window-energy normalisation, then log2(100 * E).
    """
    w = windows(sig, n_win)
    seg = (w * matlab_hanning(WINDOW))[:, :, :nfft]
    mag = np.abs(np.fft.fft(seg, n=nfft, axis=2)[:, :, :nfft // 2])
    out = np.empty((n_win, len(BANDS), sig.shape[0]))
    for b, (lo, hi) in enumerate(BANDS):
        i0, i1 = int(lo / FS * nfft), int(hi / FS * nfft)   # fix(), 1-based
        power = (mag[:, :, i0 - 1:i1] ** 2).mean(axis=2)    # -> 0-based slice
        out[:, b, :] = de_seed(power)
    return out


def agreement(a, b, label, per_band=False):
    """Correlation is affine-invariant, so it answers "is this the same
    quantity?" without needing our constants to match theirs.

    ``per_band`` matters more than it looks.  Each band spans a different number
    of FFT bins, so summing power where they averaged (or the reverse) offsets
    each band by a DIFFERENT constant.  Pooled across bands that offset shows up
    as genuine disagreement; per band it cancels.  A high per-band r with a low
    pooled r means the extraction is right and only the normalisation differs.
    """
    r, slope, offset = _r(a, b)
    print(f"  {label:22s} r={r:+.6f}  fit: a = {slope:.4f}*b + {offset:+.4f}")
    a, b = np.asarray(a, float), np.asarray(b, float)
    if per_band and a.ndim == 3 and a.shape[1] == len(BANDS):
        parts = []
        for i, (lo, hi) in enumerate(BANDS):
            rb, _, _ = _r(a[:, i, :], b[:, i, :])
            parts.append(f"{lo}-{hi}Hz {rb:+.4f}")
        print(f"  {'':22s} theo dai: " + "  ".join(parts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--subject", default="1", help="file stem in EEG_Features")
    ap.add_argument("--clips", type=int, default=3, help="how many clips to check")
    args = ap.parse_args(argv)

    feat_path = os.path.join(args.data_dir, "EEG_Features", f"{args.subject}.mat")
    prep_path = os.path.join(args.data_dir, "EEG_Preprocessed", f"{args.subject}.mat")
    for p in (feat_path, prep_path):
        if not os.path.exists(p):
            sys.exit(f"not found: {p}")

    feat = scipy.io.loadmat(feat_path)
    prep = scipy.io.loadmat(prep_path)

    print(f"subject {args.subject}   fs={FS} Hz   window={WINDOW} samples "
          f"({WINDOW / FS:g} s, non-overlapping)")

    print("\nA. Is de_{clip} a fixed transform of psd_{clip}?  (no raw signal used)")
    print(f"   for reference: log2(100) = {math.log2(100):.6f}")
    for c in range(1, args.clips + 1):
        de, psd = feat.get(f"de_{c}"), feat.get(f"psd_{c}")
        if de is None or psd is None:
            print(f"  clip {c}: missing de_ or psd_")
            continue
        agreement(de, de_from_variance(psd), f"clip {c}: vs paper eq.(14)")
        agreement(de, de_seed(psd), f"clip {c}: vs log2(100*psd)")

    print("\nB. Can we recompute de_{clip} from EEG_Preprocessed?")
    for c in range(1, args.clips + 1):
        de = feat.get(f"de_{c}")
        sig = prep.get(str(c))
        if de is None or sig is None:
            print(f"  clip {c}: missing de_{c} or preprocessed signal")
            continue
        n_win = de.shape[0]
        need = n_win * WINDOW
        print(f"  clip {c}: signal {sig.shape}, de {de.shape} -> "
              f"{n_win} windows need {need} samples, have {sig.shape[1]} "
              f"({sig.shape[1] - need} left over)")
        if sig.shape[1] < need:
            print("    signal too short for the released window count -- stopping")
            continue
        agreement(de, de_butter(sig, n_win), f"clip {c}: butterworth", True)
        agreement(de, de_stft(sig, n_win), f"clip {c}: stft 800-pt", True)
        agreement(de, de_stft(sig, n_win, NFFT_PAPER, "full"),
                  f"clip {c}: stft 256 trunc", True)
        agreement(de, de_stft(sig, n_win, NFFT_PAPER, "short"),
                  f"clip {c}: stft 256 short", True)
        agreement(de, de_seed_matlab(sig, n_win), f"clip {c}: DE_PSD.m port", True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
