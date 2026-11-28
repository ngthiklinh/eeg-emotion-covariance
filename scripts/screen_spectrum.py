"""Does a finer spectrum carry emotion that five DE bands do not?  No GPU.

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

    python scripts/screen_spectrum.py --data-dir /path/DatasetSEED-VII \\
        --per-subject 200 --d1-cache ~/eeg/wpli_200.npz
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from screen_wpli import de_window, loso_blockwise, sample_windows  # noqa: E402
from seedvii.stats import paired_test  # noqa: E402
from verify_de import FS, WINDOW, de_seed, matlab_hanning  # noqa: E402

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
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


if __name__ == "__main__":
    raise SystemExit(main())
