"""Does the spatial covariance between channels carry emotion DE does not?  No GPU.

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

    python scripts/screen_covariance.py --data-dir /path/DatasetSEED-VII \\
        --per-subject 200 --d1-cache ~/eeg/wpli_200.npz
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from screen_spectrum import same_windows  # noqa: E402
from screen_wpli import de_window, loso_blockwise, sample_windows  # noqa: E402
from seedvii.stats import paired_test  # noqa: E402
from verify_de import BANDS, FS, WINDOW, matlab_hanning  # noqa: E402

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

    ``correlation`` (PREREG A9, Part 2) scales each band's matrix to unit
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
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


if __name__ == "__main__":
    raise SystemExit(main())
