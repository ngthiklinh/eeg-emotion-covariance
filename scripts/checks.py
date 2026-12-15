"""Checks of the DE extractor and the screens of alternatives to DE.

Usage: python scripts/checks.py <command> [args]

Commands:
  verify-de     Can we recompute the released DE features from the preprocessed signal?  No GPU.
  verify-lds    Can we reproduce the released de_LDS from the released de?  No GPU.
  screen-connectivity Does co-variation carry emotion information?  Screen before building.  No GPU.
  screen-wpli   Does measured connectivity carry emotion, and is it anything the distance
  screen-spectrum Does a finer spectrum carry emotion that five DE bands do not?  No GPU.
  screen-covariance Does the spatial covariance between channels carry emotion DE does not?  No GPU.
"""
import argparse
import math
import numpy as np
import os
import scipy.io
import scipy.io as sio
import sys
from scipy import stats
from scipy.signal import butter, hilbert, sosfiltfilt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
sys.path.insert(0, _HERE)

from seedvii.config import CLIP_LABEL, N_CLASSES, SESSION_RANGES  # noqa: E402
from seedvii.montage import adjacency, load_locs, positions  # noqa: E402
from seedvii.stats import paired_test  # noqa: E402


# ==========================================================================
# verify-de
# ==========================================================================
VDE_DOC = """Can we recompute the released DE features from the preprocessed signal?  No GPU.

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


def vde_main(argv=None):
    ap = argparse.ArgumentParser(description=VDE_DOC,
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




def vde_cli():
    raise SystemExit(vde_main())


# ==========================================================================
# verify-lds
# ==========================================================================
VLDS_DOC = """Can we reproduce the released de_LDS from the released de?  No GPU.

The window-length arm measured +4.95 pp on UNSMOOTHED features, where the
baseline is 22.15%.  Every other number in this project sits on ``de_LDS``,
where the baseline is 31.08%.  So the smoothing step is worth about 9 points on
its own, and until we own it the +4.95 cannot be carried into the pipeline the
paper's 40.69% lives in.

The released file carries both arrays, so this needs no raw signal and no
guessed parameters: run a candidate smoother on ``de_`` and compare against
``de_LDS_``.

The paper cites the linear dynamical system of Shi & Lu.  With A = C = 1 that is
a random-walk Kalman filter followed by an RTS backward pass, and its behaviour
depends on ONE number -- the ratio of process to observation noise.  Scaling both
noises together leaves the gain unchanged, so scanning that ratio scans the whole
family rather than a slice of it.
"""

def lds_smooth(z, q, v0=None, predict_first=True):
    """RTS-smooth ``z`` of shape ``(T, D)`` along time, one random walk per column.

    ``q`` is the process-to-observation noise ratio (observation noise fixed at
    1, which costs no generality: only the ratio sets the Kalman gain).
    ``v0`` defaults to each column's own variance, which is what an LDS fitted
    per series would start from.

    ``predict_first`` is an initialisation detail worth a flag rather than a
    guess: whether the prior is advanced by one process step before the first
    observation is absorbed.  It changes only the head of each series, which is
    exactly the shape of a small, stubborn residual -- and a clip here can be
    as short as 13 windows, so the head is a real fraction of it.
    """
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[:, None]
    n, d = z.shape
    if n == 0:
        return z
    v0 = z.var(axis=0) if v0 is None else np.full(d, float(v0))

    xf = np.empty((n, d))          # filtered mean
    pf = np.empty((n, d))          # filtered variance
    pp = np.empty((n, d))          # one-step predicted variance

    x, p = z.mean(axis=0), v0      # the series mean is the LDS's u0
    for t in range(n):
        p_pred = p + q if (t or predict_first) else p
        pp[t] = p_pred
        k = p_pred / (p_pred + 1.0)
        x = x + k * (z[t] - x)
        p = (1.0 - k) * p_pred
        xf[t], pf[t] = x, p

    xs, ps = xf.copy(), pf.copy()
    for t in range(n - 2, -1, -1):
        j = pf[t] / pp[t + 1]
        xs[t] = xf[t] + j * (xs[t + 1] - xf[t])
        ps[t] = pf[t] + j * j * (ps[t + 1] - pp[t + 1])
    return xs


def refine(de, de_lds, q, v0s, top):
    """Once the noise ratio is pinned, the residual can only be initialisation.

    Reported as a table rather than silently taking the best, so a variant that
    wins by a hair is visible as such.
    """
    rows = []
    for v0 in v0s:
        for pf in (True, False):
            got = lds_smooth(de, q, None if v0 is None else v0, pf)
            r, slope, off = _r(de_lds, got)
            label = "var(series)" if v0 is None else f"{v0:g}"
            rows.append((r, float(np.abs(de_lds - got).max()), label, pf, slope, off))
    rows.sort(reverse=True)
    return rows[:top]


def scan(de, de_lds, ratios):
    """Best agreement over the noise-ratio family, and the runner-up, so a flat
    optimum is visible rather than reported as a discovery."""
    rows = []
    for q in ratios:
        got = lds_smooth(de, q)
        r, slope, off = _r(de_lds, got)
        rows.append((r, float(np.abs(de_lds - got).max()), q, slope, off))
    rows.sort(reverse=True)
    return rows


def vlds_main(argv=None):
    ap = argparse.ArgumentParser(description=VLDS_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--subject", default="1")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--refine", type=float, default=None,
                    help="fix the noise ratio at this value and scan the "
                         "initialisation instead, e.g. --refine 1e-3")
    args = ap.parse_args(argv)

    feat = scipy.io.loadmat(os.path.join(args.data_dir, "EEG_Features",
                                         f"{args.subject}.mat"))
    ratios = [10.0 ** e for e in np.arange(-6.0, 2.01, 0.25)]
    print(f"subject {args.subject}   scanning {len(ratios)} noise ratios "
          f"from {ratios[0]:.0e} to {ratios[-1]:.0e}")

    for c in range(1, args.clips + 1):
        de, lds = feat.get(f"de_{c}"), feat.get(f"de_LDS_{c}")
        if de is None or lds is None:
            print(f"  clip {c}: missing de_ or de_LDS_")
            continue
        t = de.shape[0]
        flat_de = de.reshape(t, -1)
        flat_lds = lds.reshape(t, -1)
        base_r, _, _ = _r(flat_lds, flat_de)
        print(f"\n  clip {c}: {t} windows, {flat_de.shape[1]} series")
        print(f"    no smoothing at all:      r={base_r:+.6f}  "
              f"max|diff|={np.abs(flat_lds - flat_de).max():.4f}")
        if args.refine is None:
            for r, md, q, slope, off in scan(flat_de, flat_lds, ratios)[:args.top]:
                print(f"    q={q:9.3e}  r={r:+.6f}  max|diff|={md:.4f}  "
                      f"fit: a = {slope:.4f}*b + {off:+.4f}")
            continue
        v0s = [None, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        print(f"    q fixed at {args.refine:g}; scanning V0 and the first step")
        for r, md, v0, pf, slope, off in refine(flat_de, flat_lds, args.refine,
                                                v0s, args.top):
            print(f"    V0={v0:>11s}  predict_first={str(pf):5s}  r={r:+.8f}  "
                  f"max|diff|={md:.5f}  fit: a = {slope:.4f}*b + {off:+.4f}")
    return 0




def vlds_cli():
    raise SystemExit(vlds_main())


# ==========================================================================
# screen-connectivity
# ==========================================================================
CONN_DOC = """Does co-variation carry emotion information?  Screen before building.  No GPU.

Every architecture we have tried -- MAET, a channel-tokenised Transformer, that
Transformer with an adversary -- reads the *same 310 numbers per window*, and all
three land at ~30 %.  Rearranging those numbers is exhausted.

Connectivity is different in kind: instead of "how strong is channel A", it asks
"do channels A and B rise and fall together over time".  That quantity is not
present in any single window's 310 numbers, so it is genuinely new information
rather than a new inductive bias over old information.

Two matrices, both computable from the released features -- no raw signal needed:

    brain-brain   62 x 62   how each channel pair co-varies across the clip
    brain-eye     62 x 33   how each channel co-varies with each eye measure

The second is the one nobody has reported on this dataset, and it targets a gap
we measured but could not explain: adding EEG to eye makes the model *worse*
(41.70 % vs 44.94 % eye alone).  A weighted sum of two summary vectors -- which
is what the released fusion computes -- cannot express "channel A active AND
eye doing X", only "trust EEG this much, eye that much".

Cost of the idea, stated up front: co-variation needs a stretch of time, so the
unit becomes one clip rather than one 4 s window.  That is 80 samples per
subject instead of ~3,500.

    python scripts/checks.py screen-connectivity --data-dir /path/to/DatasetSEED-VII

Reads LOSO accuracy for four feature sets against chance (14.29 %) and against
clip-mean DE, which is the honest baseline at the same granularity.
"""

N_BANDS, N_CHAN, N_EYE = 5, 62, 33
CHANCE = 100.0 / 7.0


def _corr(a, b=None):
    """Correlation across time.  a: (T, P) -> (P, P), or a,b -> (P, Q).

    Constant columns give 0 rather than NaN: a flat channel has no co-variation
    with anything, which is information, not a missing value.
    """
    a = a - a.mean(0, keepdims=True)
    sa = a.std(0, keepdims=True)
    sa[sa < 1e-9] = np.inf
    a = a / sa
    if b is None:
        return (a.T @ a) / len(a)
    b = b - b.mean(0, keepdims=True)
    sb = b.std(0, keepdims=True)
    sb[sb < 1e-9] = np.inf
    b = b / sb
    return (a.T @ b) / len(a)


def clip_features(data_dir, sid, min_windows=8):
    """Per clip: mean DE, brain-brain co-variation, brain-eye co-variation."""
    eeg_path = next((p for p in (os.path.join(data_dir, "EEG_Features", f"{sid}.mat"),
                                 os.path.join(data_dir, f"{sid}.mat")) if os.path.exists(p)), None)
    eye_path = next((p for p in (os.path.join(data_dir, "EYE_Features", f"{sid}.mat"),
                                 os.path.join(data_dir, f"{sid}(1).mat")) if os.path.exists(p)), None)
    if eeg_path is None or eye_path is None:
        return None
    em, ym = sio.loadmat(eeg_path), sio.loadmat(eye_path)

    iu = np.triu_indices(N_CHAN, 1)
    de_mean, cc_eeg, cc_eye, labels = [], [], [], []

    for rng in SESSION_RANGES:
        for clip in rng:
            k = f"de_LDS_{clip}"
            if k not in em or str(clip) not in ym:
                continue
            eeg = np.asarray(em[k], dtype=np.float64)          # (T, 5, 62)
            eye = np.asarray(ym[str(clip)], dtype=np.float64)  # (T, 33)
            T = min(eeg.shape[0], eye.shape[0])
            if T < min_windows:      # too short to estimate co-variation
                continue
            eeg, eye = eeg[:T], eye[:T]

            # Band-averaged channel activity over time: (T, 62).
            chan = eeg.mean(axis=1)

            de_mean.append(eeg.reshape(T, -1).mean(0))         # 310
            cc_eeg.append(_corr(chan)[iu])                     # 1891
            cc_eye.append(_corr(chan, eye).ravel())            # 62*33 = 2046
            labels.append(CLIP_LABEL[clip])

    if not labels:
        return None
    return (np.array(de_mean), np.array(cc_eeg), np.array(cc_eye),
            np.array(labels), np.full(len(labels), sid))


def _fold_sklearn(Xtr, ytr, Xte, n_comp, seed, C):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=n_comp, random_state=seed),
        # multi_class= was removed in recent sklearn; multinomial is the
        # default for multiclass with lbfgs, so passing it is both
        # unnecessary and a hard error on newer versions.
        LogisticRegression(max_iter=2000, C=C),
    )
    pipe.fit(Xtr, ytr)
    return pipe.predict(Xte)


def _fold_torch(Xtr, ytr, Xte, n_comp, seed, C, device):
    if device == "torch-cpu":
        device = "cpu"
    """The same fold on the GPU.  Must agree with _fold_sklearn -- see --check.

    sklearn minimises ``0.5||W||^2 + C * sum_i loss_i``.  Dividing through by
    ``C*n`` gives ``mean_loss + ||W||^2 / (2*C*n)``, which is the objective
    below.  Getting that constant wrong is the easy way to write a GPU path
    that runs fast and answers a different question, so --check exists.
    """
    import torch

    dt = torch.float32 if str(device).startswith("cuda") else torch.float64
    Xtr = torch.as_tensor(Xtr, dtype=dt, device=device)
    Xte = torch.as_tensor(Xte, dtype=dt, device=device)
    yt = torch.as_tensor(ytr, dtype=torch.long, device=device)

    # StandardScaler, fit on train only.
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, unbiased=False, keepdim=True)
    sd = torch.where(sd < 1e-12, torch.ones_like(sd), sd)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    # PCA, fit on train only.  Randomised, like sklearn's 'auto' at this shape.
    torch.manual_seed(seed)
    c = Xtr.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(Xtr - c, q=min(n_comp + 10, *Xtr.shape), niter=7)
    V = V[:, :n_comp]
    Ztr, Zte = (Xtr - c) @ V, (Xte - c) @ V

    classes, yidx = torch.unique(yt, return_inverse=True)
    n, k = Ztr.shape
    W = torch.zeros(k, len(classes), dtype=dt, device=device, requires_grad=True)
    b = torch.zeros(len(classes), dtype=dt, device=device, requires_grad=True)
    lam = 1.0 / (2.0 * C * n)

    opt = torch.optim.LBFGS([W, b], max_iter=500, history_size=10,
                            tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(Ztr @ W + b, yidx)
                + lam * (W * W).sum())
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return classes[(Zte @ W + b).argmax(1)].cpu().numpy()


def loso(X, y, subj, n_comp=96, seed=0, progress=False, device="cpu", C=0.1,
         per_subject=False):
    """Leave-one-subject-out accuracy.  Scaling and PCA are fit on TRAIN only.

    ``progress`` prints a fold counter.  Without it the whole 20-fold loop is
    silent for minutes and looks indistinguishable from a hang -- which is how
    it first read to a human watching it.

    ``device`` selects the backend.  "cpu" means sklearn, which is the
    reference implementation; "cuda" (or "cuda:1", ...) runs the identical fold
    in torch on that GPU.  "torch-cpu" runs the torch path on the CPU, which is
    how the two are compared without needing a GPU present.
    """
    subjects = np.unique(subj)
    accs, seen = [], []
    for s in subjects:
        tr, te = subj != s, subj == s
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        if progress:
            # A carriage return redraws one line on a terminal, but in a log
            # file it produces one enormous unreadable line -- and a detached
            # run is exactly when progress matters most.  Fall back to sparse
            # newlines when stdout is not a terminal.
            n = len(accs) + 1
            if sys.stdout.isatty():
                print(f"\r    fold {n:2d}/{len(subjects)}", end="", flush=True)
            elif n == 1 or n % 5 == 0 or n == len(subjects):
                print(f"    fold {n:2d}/{len(subjects)}", flush=True)
        k = min(n_comp, int(tr.sum()) - 1, X.shape[1])
        fold = _fold_sklearn if device == "cpu" else _fold_torch
        kw = {} if device == "cpu" else {"device": device}
        pred = fold(X[tr], y[tr], X[te], k, seed, C, **kw)
        accs.append(100.0 * (pred == y[te]).mean())
        seen.append(int(s))
    out = (float(np.mean(accs)), float(np.std(accs)), len(accs))
    # Per-subject values are what a PAIRED test needs.  Reporting only the mean
    # makes a difference look like a result when the subject-to-subject variance
    # (sd ~4-6) is shared between arms and would cancel under pairing.
    return out + (dict(zip(seen, accs)),) if per_subject else out


def conn_main():
    ap = argparse.ArgumentParser(description=CONN_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="DatasetSEED-VII")
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--device", default="cpu",
                    help="cpu runs sklearn (the reference). cuda runs the "
                         "identical fold in torch on the GPU.")
    ap.add_argument("--check", action="store_true",
                    help="run the FIRST feature set on both backends and print "
                         "them side by side before doing anything else. A GPU "
                         "path that is fast and wrong is worse than a slow one.")
    args = ap.parse_args()

    parts = []
    for sid in range(1, args.subjects + 1):
        f = clip_features(args.data_dir, sid)
        if f is not None:
            parts.append(f)
            print(f"  subject {sid:2d}: {len(f[3])} clips", flush=True)
    if len(parts) < 2:
        sys.exit("need at least 2 subjects")

    de = np.vstack([p[0] for p in parts])
    ce = np.vstack([p[1] for p in parts])
    cy = np.vstack([p[2] for p in parts])
    y = np.concatenate([p[3] for p in parts])
    subj = np.concatenate([p[4] for p in parts])

    print(f"\n{len(y)} clips from {len(parts)} subjects   "
          f"de={de.shape[1]}  brain-brain={ce.shape[1]}  brain-eye={cy.shape[1]}")
    print(f"chance {CHANCE:.2f} %\n")

    sets = [
        ("clip-mean DE (baseline)", de),
        ("brain-brain co-variation", ce),
        ("brain-eye co-variation", cy),
        ("DE + brain-eye", np.hstack([de, cy])),
        ("DE + brain-brain + brain-eye", np.hstack([de, ce, cy])),
    ]
    if args.check:
        name, X = sets[0]
        print(f"cross-check on '{name}' ({X.shape[1]} dims)", flush=True)
        cpu = loso(X, y, subj, progress=True)[0]
        print(f"\r  cpu  (sklearn)      {cpu:6.2f} %", flush=True)
        gpu = loso(X, y, subj, progress=True, device=args.device)[0]
        print(f"\r  {args.device:4} (torch)        {gpu:6.2f} %", flush=True)
        gap = abs(gpu - cpu)
        print(f"  difference          {gap:6.2f} pp   "
              f"{'OK' if gap <= 1.0 else 'TOO LARGE -- do not trust the GPU rows'}")
        if gap > 1.0:
            return 1
        print(flush=True)

    print(f"{'feature set':32} {'LOSO acc':>10} {'sd':>7} {'vs chance':>10} "
          f"{'vs DE':>8}", flush=True)
    base = None
    for name, X in sets:
        print(f"  computing {name} ({X.shape[1]} dims)...",
              end="" if sys.stdout.isatty() else "\n", flush=True)
        m, sd, n = loso(X, y, subj, progress=True, device=args.device)
        if sys.stdout.isatty():
            print("\r" + " " * 60 + "\r", end="", flush=True)
        delta = "" if base is None else f"{m - base:+8.2f}"
        if base is None:
            base = m
        print(f"{name:32} {m:9.2f}% {sd:6.2f} {m - CHANCE:+9.2f} {delta:>8}",
              flush=True)

    print(f"\nRead the last two rows against the first. Connectivity is worth")
    print(f"building only if it ADDS over clip-mean DE -- beating chance alone")
    print(f"is not enough, since DE already does that.")
    print(f"\nNote: one clip per sample, so these are NOT comparable to the 31.7%")
    print(f"window-level number. The comparison that matters is within this table.")




def conn_cli():
    raise SystemExit(conn_main())


# ==========================================================================
# screen-wpli
# ==========================================================================
WPLI_DOC = """Does measured connectivity carry emotion, and is it anything the distance
prior does not already say?  No GPU.

RGNN and DGCNN put an adjacency matrix on DE features -- a connectivity prior on
a feature that contains no connectivity, since DE is a per-channel marginal.
With the raw signal that gap can be closed, but only if two things hold, and
both are cheap to check before any model is written:

    3.1  do the edges separate the seven emotions at all?
    3.2  is measured connectivity different from anatomical distance, or is it
         just distance in disguise?

3.2 is the one that is easy to skip and decides the most. If wPLI mostly tracks
electrode distance, RGNN's min(1, delta/d^2) already supplies it and there is
nothing here to add.

wPLI rather than PLV, deliberately. Volume conduction makes two nearby
electrodes pick up one source at ~zero phase lag, which inflates PLV between
exactly the pairs that are close together -- so a PLV version of 3.2 would fail
by construction. wPLI weights by the imaginary part of the cross-spectrum and
discards that zero-lag component.

Sub-sampled by design: a few hundred windows per subject answer both questions,
where all 69,742 would cost hours and answer them no better.
"""

_wpli_HERE = os.path.dirname(os.path.abspath(__file__))



def wpli(win):
    """``(62, T) -> (n_band, 62, 62)`` weighted phase-lag index.

    ``|mean(Im S)| / mean(|Im S|)`` over time, per band, where ``S`` is the
    pairwise cross-spectrum of the analytic signal.  Both the numerator and the
    denominator use only the imaginary part, which is what makes the measure
    blind to the zero-lag mixing that volume conduction creates.
    """
    n = win.shape[0]
    out = np.zeros((len(BANDS), n, n), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        sos = butter(4, (lo, hi), btype="bandpass", fs=FS, output="sos")
        z = hilbert(sosfiltfilt(sos, win, axis=-1), axis=-1).astype(np.complex64)
        # Im(z_i conj(z_j)) without forming the complex product: that halves the
        # peak memory of the (62, 62, T) tensor, which is the expensive object.
        im = (z.imag[:, None, :] * z.real[None, :, :]
              - z.real[:, None, :] * z.imag[None, :, :])
        out[b] = np.abs(im.mean(-1)) / (np.abs(im).mean(-1) + 1e-12)
    return out


def f_oneway(x, y, k=N_CLASSES):
    """One-way ANOVA F and p over the LAST axis of ``x`` (n_samples, ...).

    Written out rather than called from scipy so it stays vectorised over the
    ~9,455 (band, edge) pairs in one pass; looping them would dominate runtime.
    """
    n = len(x)
    grand = x.mean(0)
    ss_b = np.zeros(x.shape[1:])
    ss_w = np.zeros(x.shape[1:])
    groups = 0
    for c in range(k):
        m = y == c
        if m.sum() < 2:
            continue
        groups += 1
        g = x[m]
        gm = g.mean(0)
        ss_b += m.sum() * (gm - grand) ** 2
        ss_w += ((g - gm) ** 2).sum(0)
    df_b, df_w = groups - 1, n - groups
    f = (ss_b / max(df_b, 1)) / np.maximum(ss_w / max(df_w, 1), 1e-30)
    return f, stats.f.sf(f, df_b, df_w)


def de_window(win, nfft=WINDOW):
    """The release's own DE for one window, so the probe compares connectivity
    against the feature this project actually runs on rather than a proxy."""
    han = matlab_hanning(WINDOW)
    mag = np.abs(np.fft.fft((win * han)[:, :nfft], n=nfft, axis=1)[:, :nfft // 2])
    out = np.empty((len(BANDS), win.shape[0]), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        i0, i1 = int(lo / FS * nfft), int(hi / FS * nfft)
        out[b] = de_seed((mag[:, i0 - 1:i1] ** 2).mean(axis=1))
    return out


def loso_blockwise(blocks, y, subj, n_comp=96, C=0.1, seed=0, model="logistic"):
    """LOSO logistic regression where every block gets its OWN scaler and PCA.

    The first probe concatenated 9,455 wPLI edges with 310 DE values and ran one
    PCA to 96 components over the lot. A block thirty times larger competes for
    the same component budget, so 'both' could lose to 'DE alone' because DE was
    crowded out -- which says nothing about whether connectivity adds anything.
    Here DE keeps its full 96 components and connectivity is ADDED on top with
    its own 96. Every arm, single-block ones included, goes through this same
    function, so the only thing that differs between arms is the blocks.
    All fitting is on the training subjects of each fold.

    ``model="mlp"`` swaps only the final classifier for a one-hidden-layer MLP.
    D1 recorded its own limitation: a linear probe cannot see edges that matter
    only in interaction. Everything else -- windows, per-block PCA, the split --
    stays D1's, so a different verdict can only come from the classifier.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    if model not in ("logistic", "mlp"):
        raise ValueError(f"unknown probe model {model!r}: choose logistic or mlp")
    from sklearn.preprocessing import StandardScaler

    by = {}
    for s in np.unique(subj):
        tr, te = subj != s, subj == s
        if te.sum() == 0:
            continue
        ztr, zte = [], []
        for x in blocks:
            sc = StandardScaler().fit(x[tr])
            k = min(n_comp, x.shape[1], int(tr.sum()) - 1)
            pca = PCA(n_components=k, random_state=seed).fit(sc.transform(x[tr]))
            ztr.append(pca.transform(sc.transform(x[tr])))
            zte.append(pca.transform(sc.transform(x[te])))
        ztr, zte = np.hstack(ztr), np.hstack(zte)
        sc2 = StandardScaler().fit(ztr)
        if model == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3,
                                early_stopping=True, max_iter=500, random_state=seed)
        else:
            clf = LogisticRegression(max_iter=2000, C=C)
        clf.fit(sc2.transform(ztr), y[tr])
        by[int(s)] = 100.0 * float((clf.predict(sc2.transform(zte)) == y[te]).mean())
    v = list(by.values())
    return float(np.mean(v)), float(np.std(v)), len(v), by


def sample_windows(data_dir, sid, per_subject, rng):
    prep = scipy.io.loadmat(os.path.join(data_dir, "EEG_Preprocessed", f"{sid}.mat"))
    ref = scipy.io.loadmat(os.path.join(data_dir, "EEG_Features", f"{sid}.mat"))
    pool = []
    for key in sorted((x for x in prep if not x.startswith("__")), key=int):
        clip = int(key)
        want = ref.get(f"de_{key}")
        if want is None or clip not in CLIP_LABEL:
            continue
        n_win = want.shape[0]
        if prep[key].shape[1] < n_win * WINDOW:
            continue
        pool.extend((key, w, CLIP_LABEL[clip]) for w in range(n_win))
    idx = rng.choice(len(pool), size=min(per_subject, len(pool)), replace=False)
    return prep, [pool[i] for i in idx]


def wpli_main(argv=None):
    ap = argparse.ArgumentParser(description=WPLI_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--per-subject", type=int, default=200)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--perms", type=int, default=200,
                    help="label permutations for the null in 3.1")
    ap.add_argument("--delta", type=float, default=0.06,
                    help="delta in RGNN's min(1, delta/d^2), for 3.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--probe-model", default="logistic", choices=["logistic", "mlp"],
                    help="classifier for --probe. 'mlp' is the nonlinear probe D1 lacked; "
                         "everything else stays D1's")
    ap.add_argument("--probe", action="store_true",
                    help="also run a LOSO linear probe on edges alone, DE alone, "
                         "and both. 3.1 only shows the edges separate the "
                         "classes -- DE separates them too. This asks whether "
                         "connectivity carries anything DE does not.")
    ap.add_argument("--n-comp", type=int, default=96)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    subjects = ([int(x) for x in args.subjects.split(",") if x.strip()]
                or sorted(int(f[:-4]) for f in
                          os.listdir(os.path.join(args.data_dir, "EEG_Preprocessed"))
                          if f.endswith(".mat")))

    if args.cache and os.path.exists(args.cache):
        z = np.load(args.cache)
        E, y, subj = z["E"], z["y"], z["subj"]
        D = z["D"] if "D" in z else None
        print(f"loaded {args.cache}"
              + ("" if D is not None else "  (no DE stored -- --probe needs a rebuild)"))
    else:
        iu = np.triu_indices(62, k=1)
        rows, des, ys, ss = [], [], [], []
        for sid in subjects:
            prep, picks = sample_windows(args.data_dir, sid, args.per_subject, rng)
            for key, w, lab in picks:
                win = prep[key][:, w * WINDOW:(w + 1) * WINDOW]
                rows.append(wpli(win)[:, iu[0], iu[1]])
                # Stored for the SAME windows, which is the only way the probe
                # can ask whether connectivity adds anything DE does not have.
                des.append(de_window(win))
                ys.append(lab)
                ss.append(sid)
            print(f"  subject {sid:2d}: {len(rows)} windows so far", flush=True)
        E = np.stack(rows).astype(np.float32)          # (N, 5, 1891)
        D = np.stack(des).astype(np.float32)           # (N, 5, 62)
        y = np.asarray(ys, dtype=np.int64)
        subj = np.asarray(ss, dtype=np.int64)
        if args.cache:
            np.savez_compressed(args.cache, E=E, D=D, y=y, subj=subj)
            print(f"cached to {args.cache}")

    n_edge = E.shape[-1]
    print(f"\n{len(E)} windows, {len(np.unique(subj))} subjects, "
          f"{E.shape[1]} bands x {n_edge} edges")

    print("\n3.1  Do the edges separate the seven emotions?")
    alpha = 0.05 / n_edge                                   # Bonferroni
    _, p = f_oneway(E, y)
    real = (p < alpha).mean(-1)
    null = np.empty((args.perms, E.shape[1]))
    for i in range(args.perms):
        _, pp = f_oneway(E, rng.permutation(y))
        null[i] = (pp < alpha).mean(-1)
    hi = np.percentile(null, 95, axis=0)
    print(f"     {'band':>10s}  {'real':>8s}  {'null p95':>9s}  verdict")
    for b, (lo, hib) in enumerate(BANDS):
        mark = "CARRIES" if real[b] > hi[b] else "-- at chance"
        print(f"     {f'{lo}-{hib}Hz':>10s}  {100 * real[b]:7.2f}%  "
              f"{100 * hi[b]:8.2f}%  {mark}")

    print("\n3.2  Is it distance in disguise?")
    locs = load_locs(os.path.join(args.data_dir, "channel_62_pos.locs"))
    iu = np.triu_indices(62, k=1)
    B = adjacency(positions(locs), args.delta)[iu]
    mean_edge = E.mean(0)
    print(f"     {'band':>10s}  {'spearman(C, B)':>15s}  verdict")
    for b, (lo, hib) in enumerate(BANDS):
        r = stats.spearmanr(mean_edge[b], B).correlation
        mark = "DISTANCE IN DISGUISE" if abs(r) > 0.8 else "adds something"
        print(f"     {f'{lo}-{hib}Hz':>10s}  {r:+15.3f}  {mark}")
    print("\nBoth must pass for D1 to be worth building.")

    if args.probe:
        if D is None:
            print("\n--probe needs DE in the cache; delete it and re-run.")
            return 1
        print("\nProbe  Does connectivity carry anything DE does not?")
        print(f"       LOSO {args.probe_model} probe, PCA to {args.n_comp} PER BLOCK, C={args.C}")
        flat_e = E.reshape(len(E), -1)
        flat_d = D.reshape(len(D), -1)
        arms = [("DE mot minh", [flat_d]),
                ("canh mot minh", [flat_e]),
                ("ca hai", [flat_d, flat_e])]
        res = {}
        for name, blocks in arms:
            mean, sd, n, by_subj = loso_blockwise(blocks, y, subj, n_comp=args.n_comp,
                                                  C=args.C, seed=args.seed,
                                                  model=args.probe_model)
            res[name] = by_subj
            dims = sum(b.shape[1] for b in blocks)
            print(f"       {name:16s} {dims:6d} chieu  {mean:6.2f} %  "
                  f"sd {sd:5.2f}  n={n}", flush=True)
        # Paired, for the reason loso's docstring gives: the arms share these
        # subjects, and the spread between subjects dwarfs the effect.
        for lhs, rhs, q in (("ca hai", "DE mot minh", "connectivity them gi ngoai DE"),
                            ("canh mot minh", "DE mot minh", "connectivity mot minh so voi DE")):
            common = sorted(set(res[lhs]) & set(res[rhs]))
            t = paired_test([res[lhs][s] for s in common],
                            [res[rhs][s] for s in common])
            up = sum(res[lhs][s] > res[rhs][s] for s in common)
            print(f"\n       {lhs}  -  {rhs}   ({q})")
            print(f"       {t['mean_diff']:+.2f} pp   CI [{t['ci_lo']:+.2f}, "
                  f"{t['ci_hi']:+.2f}]   p={t['p']:.4f}   {up}/{len(common)} nguoi")
            print("       -> " + ("KHAC BIET" if t["ci_lo"] > 0 or t["ci_hi"] < 0
                                  else "khong phan biet duoc voi nhieu"))
    return 0




def wpli_cli():
    raise SystemExit(wpli_main())


# ==========================================================================
# screen-spectrum
# ==========================================================================
SPEC_DOC = """Does a finer spectrum carry emotion that five DE bands do not?  No GPU.

DE collapses each band to one number: 8-14 Hz becomes a single alpha value, so
where inside the band the power sits is lost. After D1 (connectivity adds
nothing to DE, linear and MLP probes alike) the one EEG-only source this
project has not measured is that within-band shape.

The comparison is D1's, on D1's own windows:

  * the same 4,000 windows -- the sampling loop is replayed with D1's seed, and
    the recomputed DE must match the DE stored in D1's cache or the run stops;
  * the same log-power convention and the same full-800-sample Hanning FFT as
    the DE, so the ONLY difference between the arms is band resolution;
  * the same probe (loso_blockwise: per-block PCA, LOSO, paired over subjects).

Rule, fixed before running: a fine-spectrum architecture is built only if
"fine" or "both" beats "DE" with a CI that excludes 0.

    python scripts/checks.py screen-spectrum --data-dir /path/DatasetSEED-VII \
        --per-subject 200 --d1-cache ~/eeg/wpli_200.npz
"""

_spec_HERE = os.path.dirname(os.path.abspath(__file__))


FINE_LO, FINE_HI = 1, 49        # Hz: the span of DE's five bands


def fine_spectrum(win, lo=FINE_LO, hi=FINE_HI):
    """``(n_ch, 800) -> (n_ch, hi - lo)`` log power in 1-Hz bins.

    Same Hanning window, same full-length FFT and same log2(100 P) as the
    full-window DE, so a difference against DE can only come from resolution.
    """
    han = matlab_hanning(WINDOW)
    power = np.abs(np.fft.fft(win * han, n=WINDOW, axis=1)[:, :WINDOW // 2]) ** 2
    res = FS / WINDOW                                   # 0.25 Hz per FFT bin
    out = np.empty((win.shape[0], hi - lo), dtype=np.float32)
    for k, f in enumerate(range(lo, hi)):
        i0, i1 = int(round(f / res)), int(round((f + 1) / res))
        out[:, k] = de_seed(power[:, i0:i1].mean(axis=1))
    return out


def same_windows(D, y, subj, D_ref, y_ref, subj_ref, atol=1e-3):
    """True when two sets are the same windows in the same order."""
    return (D.shape == D_ref.shape and np.array_equal(y, y_ref)
            and np.array_equal(subj, subj_ref)
            and bool(np.allclose(D, D_ref, atol=atol)))


def spec_main(argv=None):
    ap = argparse.ArgumentParser(description=SPEC_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--per-subject", type=int, default=200)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d1-cache", default=None,
                    help="D1's wpli cache: its DE must match, proving the windows are D1's")
    ap.add_argument("--cache", default=None, help="store/reuse the fine spectra here")
    ap.add_argument("--probe-model", default="logistic", choices=["logistic", "mlp"])
    ap.add_argument("--n-comp", type=int, default=96)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args(argv)

    if args.cache and os.path.exists(args.cache):
        z = np.load(args.cache)
        S, D, y, subj = z["S"], z["D"], z["y"], z["subj"]
        print(f"loaded {args.cache}")
    else:
        # Replays D1's sampling loop exactly: one generator, subjects in order.
        rng = np.random.default_rng(args.seed)
        subjects = ([int(x) for x in args.subjects.split(",") if x.strip()]
                    or sorted(int(f[:-4]) for f in
                              os.listdir(os.path.join(args.data_dir, "EEG_Preprocessed"))
                              if f.endswith(".mat")))
        Ss, Ds, ys, ss_ = [], [], [], []
        for sid in subjects:
            prep, picks = sample_windows(args.data_dir, sid, args.per_subject, rng)
            for key, w, lab in picks:
                win = prep[key][:, w * WINDOW:(w + 1) * WINDOW]
                Ss.append(fine_spectrum(win))
                Ds.append(de_window(win))
                ys.append(lab)
                ss_.append(sid)
            print(f"  subject {sid:2d}: {len(ys)} windows so far", flush=True)
        S, D = np.stack(Ss), np.stack(Ds)
        y, subj = np.array(ys), np.array(ss_)
        if args.cache:
            np.savez_compressed(args.cache, S=S, D=D, y=y, subj=subj)
            print(f"cached to {args.cache}")

    if args.d1_cache:
        z = np.load(args.d1_cache)
        if "D" not in z or not same_windows(D, y, subj, z["D"], z["y"], z["subj"]):
            print("these are NOT D1's windows -- refusing to compare against D1")
            return 1
        print(f"same windows as D1 ({args.d1_cache}): yes")

    print(f"\n{len(y)} windows, {len(np.unique(subj))} subjects")
    print(f"Probe  Does a 1-Hz spectrum carry anything 5-band DE does not?")
    print(f"       LOSO {args.probe_model} probe, PCA to {args.n_comp} PER BLOCK, C={args.C}")
    arms = [("DE 5 dai", [D.reshape(len(D), -1)]),
            ("pho 1 Hz", [S.reshape(len(S), -1)]),
            ("ca hai", [D.reshape(len(D), -1), S.reshape(len(S), -1)])]
    res = {}
    for name, blocks in arms:
        mean, sd, n, by = loso_blockwise(blocks, y, subj, n_comp=args.n_comp, C=args.C,
                                         seed=args.seed, model=args.probe_model)
        res[name] = by
        print(f"       {name:10s} {sum(b.shape[1] for b in blocks):6d} chieu  "
              f"{mean:6.2f} %  sd {sd:5.2f}  n={n}", flush=True)
    for lhs in ("pho 1 Hz", "ca hai"):
        common = sorted(set(res[lhs]) & set(res["DE 5 dai"]))
        t = paired_test([res[lhs][s] for s in common], [res["DE 5 dai"][s] for s in common])
        up = sum(res[lhs][s] > res["DE 5 dai"][s] for s in common)
        print(f"\n       {lhs}  -  DE 5 dai")
        print(f"       {t['mean_diff']:+.2f} pp   CI [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]"
              f"   p={t['p']:.4f}   {up}/{len(common)} nguoi")
        print("       -> " + ("KHAC BIET" if t["ci_lo"] > 0 or t["ci_hi"] < 0
                              else "khong phan biet duoc voi nhieu"))
    print("\nRule: build only if 'pho 1 Hz' or 'ca hai' beats DE with a CI excluding 0.")
    return 0




def spec_cli():
    raise SystemExit(spec_main())


# ==========================================================================
# screen-covariance
# ==========================================================================
SCOV_DOC = """Does the spatial covariance between channels carry emotion DE does not?  No GPU.

DE gives one number per channel and band, so it describes each electrode ALONE:
every relation between electrodes is discarded.  Three sources beyond DE have
been measured and came back null -- phase connectivity (D1, wPLI), the time
axis inside the window (D3), and frequency resolution inside a band (the 1-Hz
spectrum).  The one left is the amplitude covariance between channels, the
representation classical BCI work is built on (covariance matrices read in their
Riemannian geometry).

It is the complement of D1, not a repeat of it: wPLI is built from the IMAGINARY
part of the cross-spectrum (phase lag, deliberately blind to amplitude), and the
covariance here is its REAL part (amplitude and spatial mixing, blind to nothing
else).

The comparison is D1's, on D1's own windows:

  * the same 4,000 windows -- the sampling loop is replayed with D1's seed, and
    the recomputed DE must match the DE stored in D1's cache or the run stops;
  * the same Hanning window, the same full-800-sample FFT and the same band
    edges as the DE, so the ONLY difference is what is kept from them;
  * the same probe (loso_blockwise: per-block PCA, LOSO, paired over subjects).

Each band's covariance is regularised by a FIXED shrinkage (0.1, set before the
run, not swept) and mapped to its matrix logarithm -- the log-Euclidean tangent
space, where a linear probe can read it.  62 channels give 1,953 numbers per
band, 9,765 over five bands, against DE's 310.

Rule, fixed before running: a covariance architecture is built only if "hiep
phuong sai" or "ca hai" beats "DE" with a CI that excludes 0.

    python scripts/checks.py screen-covariance --data-dir /path/DatasetSEED-VII \
        --per-subject 200 --d1-cache ~/eeg/wpli_200.npz
"""

_scov_HERE = os.path.dirname(os.path.abspath(__file__))


#: Fixed before the run, never swept: a covariance estimated from 800 samples
#: over 62 channels is singular without it, and choosing the value that scores
#: best would be the same selection artifact every other arm is guarded against.
SHRINKAGE = 0.1


def oas_rho(c, n_obs):
    """Oracle Approximating Shrinkage's own weight towards the identity.

    The fixed 0.1 this project reports is a constant applied to every band, but
    the bands are not alike: at a 4 s window delta averages thirteen frequency
    bins into a 62x62 matrix and gamma averages seventy-two. A constant
    over-shrinks one and under-shrinks the other. OAS reads the weight off the
    data, which is what HEART uses and what the fixed constant stands in for.

    ``n_obs`` is taken as the number of bins averaged. A complex bin carries
    about two real degrees of freedom, so this is the conservative reading and
    shrinks slightly harder than the truth.
    """
    n = c.shape[0]
    mu = np.trace(c) / n
    s2 = float(np.sum(c * c))
    tr2 = float(np.trace(c)) ** 2
    num = (1.0 - 2.0 / n) * s2 + tr2
    den = (n_obs + 1.0 - 2.0 / n) * (s2 - tr2 / n)
    return 1.0 if den <= 0 else float(min(1.0, num / den))


def band_covariance(win, shrinkage=SHRINKAGE, correlation=False):
    """``(n_ch, T) -> (n_bands, n_ch, n_ch)`` shrunk band-limited covariance.

    Built from the same tapered FFT as the DE: for the bins of one band, the
    cross-spectrum ``F F^H`` averaged over bins is the band-limited covariance
    (Parseval), and its diagonal is the band power DE takes the log of.  So the
    diagonal carries no more than DE does, and everything new is off-diagonal.

    The transform length follows the window handed in rather than a constant, so
    a longer window widens every band's bin count in step and the band edges
    stay at the same frequencies. At the release's 800 samples this is byte for
    byte what it always was.

    ``shrinkage`` may be the string ``"oas"``, which estimates the weight per
    band instead of applying one constant to all five.

    ``correlation`` scales each band's matrix to unit
    diagonal before the shrinkage, so channel power is removed and only the
    coupling between channels is left.
    """
    n_fft = win.shape[1]
    han = matlab_hanning(n_fft)
    f = np.fft.fft(win * han, n=n_fft, axis=1)[:, :n_fft // 2]
    n_ch = win.shape[0]
    out = np.empty((len(BANDS), n_ch, n_ch))
    for b, (lo, hi) in enumerate(BANDS):
        # de_window's band edges exactly: fix(f/fs*N) read 1-based, so the
        # diagonal of what comes out IS the power DE takes the log of, and any
        # win for this arm has to come from off-diagonals.
        i0, i1 = int(lo / FS * n_fft), int(hi / FS * n_fft)
        fb = f[:, i0 - 1:i1]
        c = (fb @ fb.conj().T).real / fb.shape[1]
        c = 0.5 * (c + c.T)                      # kill float asymmetry
        if correlation:
            d = np.sqrt(np.clip(np.diag(c), 1e-30, None))
            c = c / np.outer(d, d)
        rho = (oas_rho(c, fb.shape[1]) if shrinkage == "oas"
               else float(shrinkage))
        out[b] = (1.0 - rho) * c + rho * (np.trace(c) / n_ch) * np.eye(n_ch)
    return out


def tangent(cov):
    """``(n_bands, n_ch, n_ch) -> (n_bands * n_ch (n_ch + 1) / 2,)`` log-Euclidean.

    The matrix logarithm maps the cone of positive-definite matrices to a flat
    space, which is what lets a LINEAR probe read covariance at all; without it
    the probe would be asked to learn a curved geometry from 4,000 windows.
    Off-diagonal entries are scaled by sqrt(2) so the vector's Euclidean norm is
    the matrix's Frobenius norm -- the usual convention, and it keeps the
    diagonal (which DE already has) from dominating.
    """
    iu = np.triu_indices(cov.shape[-1], k=1)
    parts = []
    for c in cov:
        w, v = np.linalg.eigh(c)
        logc = (v * np.log(np.maximum(w, 1e-12))) @ v.T
        vec = np.empty(len(logc) + len(iu[0]))
        vec[:len(logc)] = np.diag(logc)
        vec[len(logc):] = np.sqrt(2.0) * logc[iu]
        parts.append(vec)
    return np.concatenate(parts).astype(np.float32)


def tangent_window(win, shrinkage=SHRINKAGE):
    return tangent(band_covariance(win, shrinkage))


def scov_main(argv=None):
    ap = argparse.ArgumentParser(description=SCOV_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--per-subject", type=int, default=200)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d1-cache", default=None,
                    help="D1's wpli cache: its DE must match, proving the windows are D1's")
    ap.add_argument("--cache", default=None, help="store/reuse the tangent vectors here")
    ap.add_argument("--probe-model", default="logistic", choices=["logistic", "mlp"])
    ap.add_argument("--n-comp", type=int, default=96)
    ap.add_argument("--C", type=float, default=0.1)
    args = ap.parse_args(argv)

    if args.cache and os.path.exists(args.cache):
        z = np.load(args.cache)
        T, D, y, subj = z["T"], z["D"], z["y"], z["subj"]
        print(f"loaded {args.cache}")
    else:
        # Replays D1's sampling loop exactly: one generator, subjects in order.
        rng = np.random.default_rng(args.seed)
        subjects = ([int(x) for x in args.subjects.split(",") if x.strip()]
                    or sorted(int(f[:-4]) for f in
                              os.listdir(os.path.join(args.data_dir, "EEG_Preprocessed"))
                              if f.endswith(".mat")))
        Ts, Ds, ys, ss_ = [], [], [], []
        for sid in subjects:
            prep, picks = sample_windows(args.data_dir, sid, args.per_subject, rng)
            for key, w, lab in picks:
                win = prep[key][:, w * WINDOW:(w + 1) * WINDOW]
                Ts.append(tangent_window(win))
                Ds.append(de_window(win))
                ys.append(lab)
                ss_.append(sid)
            print(f"  subject {sid:2d}: {len(ys)} windows so far", flush=True)
        T, D = np.stack(Ts), np.stack(Ds)
        y, subj = np.array(ys), np.array(ss_)
        if args.cache:
            np.savez_compressed(args.cache, T=T, D=D, y=y, subj=subj)
            print(f"cached to {args.cache}")

    if args.d1_cache:
        z = np.load(args.d1_cache)
        if "D" not in z or not same_windows(D, y, subj, z["D"], z["y"], z["subj"]):
            print("these are NOT D1's windows -- refusing to compare against D1")
            return 1
        print(f"same windows as D1 ({args.d1_cache}): yes")

    print(f"\n{len(y)} windows, {len(np.unique(subj))} subjects")
    print("Probe  Does the covariance between channels carry what DE cannot?")
    print(f"       LOSO {args.probe_model} probe, PCA to {args.n_comp} PER BLOCK, "
          f"C={args.C}, shrinkage {SHRINKAGE}")
    arms = [("DE 5 dai", [D.reshape(len(D), -1)]),
            ("hiep phuong sai", [T.reshape(len(T), -1)]),
            ("ca hai", [D.reshape(len(D), -1), T.reshape(len(T), -1)])]
    res = {}
    for name, blocks in arms:
        mean, sd, n, by = loso_blockwise(blocks, y, subj, n_comp=args.n_comp, C=args.C,
                                         seed=args.seed, model=args.probe_model)
        res[name] = by
        print(f"       {name:16s} {sum(b.shape[1] for b in blocks):6d} chieu  "
              f"{mean:6.2f} %  sd {sd:5.2f}  n={n}", flush=True)
    for lhs in ("hiep phuong sai", "ca hai"):
        common = sorted(set(res[lhs]) & set(res["DE 5 dai"]))
        t = paired_test([res[lhs][s] for s in common], [res["DE 5 dai"][s] for s in common])
        up = sum(res[lhs][s] > res["DE 5 dai"][s] for s in common)
        print(f"\n       {lhs}  -  DE 5 dai")
        print(f"       {t['mean_diff']:+.2f} pp   CI [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]"
              f"   p={t['p']:.4f}   {up}/{len(common)} nguoi")
        print("       -> " + ("KHAC BIET" if t["ci_lo"] > 0 or t["ci_hi"] < 0
                              else "khong phan biet duoc voi nhieu"))
    print("\nRule: build only if 'hiep phuong sai' or 'ca hai' beats DE "
          "with a CI excluding 0.")
    return 0




def scov_cli():
    raise SystemExit(scov_main())


COMMANDS = {
    "verify-de": vde_cli,
    "verify-lds": vlds_cli,
    "screen-connectivity": conn_cli,
    "screen-wpli": wpli_cli,
    "screen-spectrum": spec_cli,
    "screen-covariance": scov_cli,
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        return 2
    sys.argv = [f"{os.path.basename(sys.argv[0])} {argv[0]}"] + argv[1:]
    return COMMANDS[argv[0]]()


if __name__ == "__main__":
    raise SystemExit(main())
