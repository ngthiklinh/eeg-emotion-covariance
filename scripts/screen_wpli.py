"""Does measured connectivity carry emotion, and is it anything the distance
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
import argparse
import math
import os
import sys

import numpy as np
import scipy.io
from scipy import stats
from scipy.signal import butter, hilbert, sosfiltfilt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from seedvii.config import CLIP_LABEL, N_CLASSES  # noqa: E402
from seedvii.montage import adjacency, load_locs, positions  # noqa: E402
from screen_connectivity import loso  # noqa: E402
from seedvii.stats import paired_test  # noqa: E402
from verify_de import BANDS, FS, WINDOW, de_seed, matlab_hanning  # noqa: E402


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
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


if __name__ == "__main__":
    raise SystemExit(main())
