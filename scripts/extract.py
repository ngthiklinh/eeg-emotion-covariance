"""DE and band-wise covariance features.

Usage: python scripts/extract.py <command> [args]

Commands:
  de            Rebuild the DE features from EEG_Preprocessed, with the window length as a knob.
  cov           Extract band-wise covariance features, in the shape the DE pipeline uses.
"""
import argparse
import numpy as np
import os
import scipy.io
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
sys.path.insert(0, _HERE)

from checks import BANDS, FS, SHRINKAGE, WINDOW, band_covariance, de_seed, de_window, lds_smooth, matlab_hanning, tangent, windows  # noqa: E402


# ==========================================================================
# de
# ==========================================================================
DE_DOC = """Rebuild the DE features from EEG_Preprocessed, with the window length as a knob.

`checks.py verify-de` reproduced the released arrays to r = +0.999999, per band, on every
band -- so the extraction is now ours.  It also showed what that extraction does:
``fft(hanning(800) .* x, 256)`` in MATLAB truncates to the first 256 samples, so
a feature labelled "4 seconds" describes the first **1.28 seconds** and discards
the remaining 2.72.

This writes a parallel EEG_Features directory so that fact becomes an experiment
instead of a footnote.  ``--nfft 256`` reproduces the release; ``--nfft 800``
uses the whole window.  Same 310 dimensions, same 4 s windowing, same clips,
same protocol -- one difference.

The output directory only needs EEG_Features and EYE_Features: labels come from
CLIP_LABEL in config.py, not from disk.  EYE_Features is symlinked, never
copied, so the eye side is provably identical rather than merely intended to be.
"""

#: The smoothing the release actually used, recovered exactly: scanning the
#: noise ratio picked q = 1e-3 as a sharp peak on every clip, and fixing it and
#: scanning the initialisation gave max|diff| = 0.00000 with r = 1.00000000 at
#: V0 = 0.1 with no prediction step before the first update.  Not fitted per
#: clip -- one setting reproduces every clip, which is what a hard-coded
#: constant looks like from the outside.
LDS_Q = 1e-3
LDS_V0 = 0.1
LDS_PREDICT_FIRST = False


def de_features(sig, n_win, nfft, tapers=0):
    """DE_PSD.m with the transform length -- and optionally the taper -- exposed.

    At nfft=256 this is the released extraction, bit for bit up to floating
    point.  At nfft=800 every sample of the window reaches the transform, and
    the bins get finer (0.25 Hz rather than 0.78), so each band is averaged over
    proportionally more of them -- delta goes from ~5 bins to ~16, and stops
    being decided by the DC bin alone.

    ``tapers=K`` replaces the single Hann with K Slepian (DPSS) tapers at
    NW=(K+1)/2 and averages their power.  The motivation is the same mechanism
    the window repair exploited: a single Hann all but discards the samples
    near both edges, and the tapers jointly weight the window far more evenly,
    so each power estimate rests on more effective samples.  Band averaging
    already buys much of that, so the expected gain is modest.  DPSS tapers are
    unit-energy where hanning(800) is not; the difference is a constant offset
    in log power, which per-session normalisation removes.
    """
    raw = windows(sig, n_win)                                   # (n_win, ch, 800)
    if tapers:
        if nfft != WINDOW:
            raise ValueError("multitaper is defined on the whole window; "
                             f"got nfft={nfft}, window={WINDOW}")
        from scipy.signal.windows import dpss
        power = np.zeros(raw.shape[:2] + (nfft // 2,))
        # One taper at a time: the stacked (n_win, ch, K, 800) complex tensor is
        # hundreds of MB for a long clip, and summing costs the same.
        for taper in dpss(WINDOW, (tapers + 1) / 2.0, Kmax=tapers):
            power += np.abs(np.fft.fft(raw * taper, n=nfft, axis=2)[:, :, :nfft // 2]) ** 2
        power /= tapers
    else:
        seg = raw * matlab_hanning(WINDOW)
        if nfft < WINDOW:
            seg = seg[:, :, :nfft]
        power = np.abs(np.fft.fft(seg, n=nfft, axis=2)[:, :, :nfft // 2]) ** 2
    out = np.empty((n_win, len(BANDS), sig.shape[0]), dtype=np.float64)
    for b, (lo, hi) in enumerate(BANDS):
        i0, i1 = int(lo / FS * nfft), int(hi / FS * nfft)   # fix(), 1-based
        out[:, b, :] = de_seed(power[:, :, i0 - 1:i1].mean(axis=2))
    return out


def lds_suffix(q):
    """``3e-3 -> 'q3em3'``.  No dot: the name becomes a MATLAB variable name in
    the .mat file, where '.' is not allowed."""
    if not 0.0 < q < 1.0:
        raise ValueError(f"LDS noise ratio must be in (0, 1), got {q}")
    mant, exp = f"{q:.0e}".split("e")
    return f"q{mant}em{abs(int(exp))}"


def feature_name(nfft, lds, q=LDS_Q, tapers=0, drop_tag=""):
    """Default names stay exactly as before (de256, de800lds, ...), so every
    feature directory and job_id already on disk keeps its meaning; a knob only
    enters the name when it leaves the released setting.

    ``drop_tag`` goes BEFORE the lds suffix, matching `extract.py cov`. The two
    scripts used to disagree about that -- de800lds+nof against cov800+nof+lds
    -- and run_artifact.sh, written against the covariance convention, asked the
    runner for a feature name the DE files did not carry. Extraction succeeded,
    three arms then loaded nothing, and the failure surfaced only as an empty
    results directory hours later.
    """
    name = f"de{nfft}"
    if tapers:
        name += f"mt{tapers}"
    name += drop_tag
    if lds:
        name += "lds"
        if q != LDS_Q:
            name += lds_suffix(q)
    return name


def last_seconds(sig, seconds):
    """The last ``seconds`` of a ``(ch, T)`` clip, or ``None`` if it is shorter.

    FACED and EmoEEG-MC release the last
    30 s of each clip, SEED-VII the whole clip. Cropping SEED-VII the same way,
    BEFORE windowing and smoothing, gives it their amount of signal per clip.
    """
    n = int(round(seconds * FS))
    return sig[:, -n:] if sig.shape[1] >= n else None


def align_last(sig, seconds, window=WINDOW):
    """The whole clip with its head trimmed so that the window grid ends on the
    grid of ``last_seconds(sig, seconds)``, or ``None`` if the clip is shorter.

    the cropped signal is windowed from its
    own first sample, the whole clip from sample 0, so the two grids are offset
    by ``(T - n) % window`` samples (modulo the window). Dropping the
    first ``(T - n) % window`` samples puts every window of the crop on the
    whole-clip grid while the features still see the whole clip before it.
    """
    n = int(round(seconds * FS))
    t = sig.shape[1]
    if t < n:
        return None
    return sig[:, (t - n) % window:]


def align_tag(seconds):
    """``30 -> 'g30'``; empty when no alignment is asked for."""
    if not seconds:
        return ""
    if seconds != int(seconds):
        raise ValueError(f"--align-last must be whole seconds, got {seconds}")
    return f"g{int(seconds)}"


def crop_tag(seconds):
    """``30 -> 'l30'``; empty when no crop is asked for."""
    if not seconds:
        return ""
    if seconds != int(seconds):
        raise ValueError(f"--last-seconds must be whole seconds, got {seconds}")
    return f"l{int(seconds)}"


def subject_ids(data_dir):
    d = os.path.join(data_dir, "EEG_Preprocessed")
    return sorted(int(f[:-4]) for f in os.listdir(d) if f.endswith(".mat"))


def de_channel_keep(drop_arg, montage, channels_arg=""):
    """Indices to keep, or ``None`` when no group was dropped.

    The tag is returned with them so the feature name records the drop: two
    feature sets that differ in their channels must not share a name, or a later
    read would pair rows that were computed from different electrodes.
    """
    if channels_arg.strip():
        if drop_arg.strip():
            sys.exit("--channels and --drop both choose channels; pass one")
        if not montage:
            sys.exit("--channels needs --montage: a .locs file or a text list "
                     "of the recording's channel names")
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "src"))
        from seedvii.montage import channel_names, select_channels
        wanted = [c.strip() for c in channels_arg.split(",") if c.strip()]
        try:
            keep = select_channels(channel_names(montage), wanted)
        except ValueError as exc:
            sys.exit(str(exc))
        return keep, f"ch{len(keep)}"
    if not drop_arg.strip():
        return None, ""
    if not montage:
        sys.exit("--drop needs --montage: channel_62_pos.locs, or a text list "
                 "of the recording's channel names")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "src"))
    from seedvii.montage import channel_names, group_by_rule, keep_channels, load_locs
    groups = [g.strip() for g in drop_arg.split(",") if g.strip()]
    if montage.endswith(".locs"):
        keep = keep_channels(load_locs(montage), groups)
    else:
        # groups by the naming rule, for montages without a .locs.
        names = channel_names(montage)
        gone = {n for g in groups for n in group_by_rule(names, g)}
        keep = [i for i, n in enumerate(names) if n not in gone]
    return keep, "no" + "".join(g[0] for g in sorted(groups))


def de_main(argv=None):
    ap = argparse.ArgumentParser(description=DE_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nfft", type=int, default=WINDOW,
                    help=f"transform length. 256 reproduces the release; "
                         f"{WINDOW} uses the whole 4 s window (default)")
    ap.add_argument("--name", default=None,
                    help="key prefix, default de{nfft}. Pass this to the "
                         "runner's --feature.")
    ap.add_argument("--lds", action="store_true",
                    help="apply the release's LDS smoothing after extraction. "
                         "With --nfft 256 this reproduces de_LDS exactly; with "
                         "--nfft 800 it is the released pipeline with the "
                         "truncated window repaired, and nothing else changed.")
    ap.add_argument("--lds-q", type=float, default=LDS_Q,
                    help=f"LDS process-to-observation noise ratio. {LDS_Q:g} is the "
                         "release's own value, recovered exactly -- tuned for the "
                         "truncated 1.28 s features, which are much noisier than "
                         "full-window ones, so the best smoothing may differ.")
    ap.add_argument("--tapers", type=int, default=0,
                    help="0 = the release's single Hann; K > 0 = K DPSS tapers at "
                         "NW=(K+1)/2, whole window only")
    ap.add_argument("--subjects", default="", help="e.g. 1,2,3; default all")
    ap.add_argument("--drop", default="",
                    help="comma list of channel groups to remove BEFORE the "
                         "features are computed: 'frontal' for the electrodes "
                         "blinks and saccades dominate, 'temporal' for the ones "
                         "jaw and neck muscle dominate. Both artifact families "
                         "are locked to the film rather than to the viewer, so "
                         "an effect that survives their removal is not carried "
                         "by them. Needs --montage.")
    ap.add_argument("--channels", default="",
                    help="comma list of channel NAMES to keep, e.g. "
                         "Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2,Cz "
                         "Read against --montage; the "
                         "feature name gains ch<N>.")
    ap.add_argument("--montage", default="",
                    help="channel_62_pos.locs; the channel order of the drop "
                         "is read from it rather than hard-coded")
    ap.add_argument("--last-seconds", type=float, default=0.0,
                    help="keep only the last N s of each clip before windowing "
                         "; the window count then comes from the "
                         "cropped signal and the name gains l<N>")

    ap.add_argument("--align-last", type=float, default=0.0,
                    help="keep the whole clip but trim its head so the window "
                         "grid matches that of --last-seconds N; the name "
                         "gains g<N>")

    args = ap.parse_args(argv)

    if args.last_seconds and args.align_last:
        sys.exit("--last-seconds and --align-last are exclusive")
    if args.lds_q != LDS_Q and not args.lds:
        sys.exit("--lds-q only means something with --lds")

    if args.nfft > WINDOW:
        sys.exit(f"--nfft cannot exceed the {WINDOW}-sample window")
    keep, drop_tag = de_channel_keep(args.drop, args.montage, args.channels)
    drop_tag += crop_tag(args.last_seconds) + align_tag(args.align_last)
    name = (args.name
            or feature_name(args.nfft, args.lds, args.lds_q, args.tapers, drop_tag))
    out_feat = os.path.join(args.out_dir, "EEG_Features")
    os.makedirs(out_feat, exist_ok=True)
    # SEED-VII ships eye features and they are linked, never copied. A dataset
    # without them (FACED, EmoEEG-MC, converted by scripts/convert.py) is
    # EEG-only, and the runner refuses any arm that would read the eye.
    src_feat = os.path.join(args.data_dir, "EYE_Features")
    link = os.path.join(args.out_dir, "EYE_Features")
    if os.path.isdir(src_feat):
        if not os.path.exists(link):
            os.symlink(os.path.abspath(src_feat), link)
            print(f"symlinked EYE_Features -> {os.path.abspath(src_feat)}")
    else:
        print("no EYE_Features: EEG-only dataset, nothing to link")
    # The intensity index lives beside the raw recordings, and the runner looks
    # for it under whatever --data-dir it was given -- which is this feature
    # directory, not the dataset. Linking it here is the same move EYE_Features
    # already needed, and without it --min-intensity fails per job with a
    # FileNotFoundError that names a path nobody chose.
    idx = os.path.join(args.data_dir, "prepared_release")
    if os.path.isdir(idx) and not os.path.exists(os.path.join(args.out_dir,
                                                              "prepared_release")):
        os.symlink(os.path.abspath(idx),
                   os.path.join(args.out_dir, "prepared_release"))
        print(f"symlinked prepared_release -> {os.path.abspath(idx)}")
    # The feature NAME is assembled here and has now been mistyped twice in a
    # runner script -- de800ldsnof against de800noflds, and cov800atsubjlds
    # against cov800atsublds. Both times extraction succeeded and the run
    # loaded nothing. Writing it down ends the guessing: a runner reads this
    # file instead of rebuilding the name from the flags.
    with open(os.path.join(args.out_dir, "FEATURE"), "w") as fh:
        fh.write(name + "\n")

    ids = ([int(x) for x in args.subjects.split(",") if x.strip()]
           or subject_ids(args.data_dir))
    print(f"feature {name!r}   nfft={args.nfft}   "
          f"{'RELEASED extraction' if args.nfft == 256 else 'full window'}   "
          f"{f'LDS q={args.lds_q:g}' if args.lds else 'unsmoothed'}   "
          f"{f'{args.tapers} DPSS tapers' if args.tapers else 'Hann'}   "
          f"{len(ids)} subjects")

    for sid in ids:
        prep = scipy.io.loadmat(os.path.join(args.data_dir,
                                             "EEG_Preprocessed", f"{sid}.mat"))
        # Window counts must match the release exactly, or a later comparison
        # would differ in sample count as well as in extraction.
        # The released features fix SEED-VII's window counts. A converted
        # dataset has none, and the count then comes from the signal itself.
        ref_path = os.path.join(args.data_dir, "EEG_Features", f"{sid}.mat")
        ref = scipy.io.loadmat(ref_path) if os.path.exists(ref_path) else {}
        out, skipped = {}, []
        for key in sorted((k for k in prep if not k.startswith("__")), key=int):
            sig = prep[key]
            if keep is not None:
                sig = sig[keep]
            if args.last_seconds or args.align_last:
                sig = (last_seconds(sig, args.last_seconds) if args.last_seconds
                       else align_last(sig, args.align_last))
                if sig is None:
                    skipped.append(key)
                    continue
                n_win = sig.shape[1] // WINDOW
            else:
                want = ref.get(f"de_{key}")
                n_win = want.shape[0] if want is not None else sig.shape[1] // WINDOW
            if sig.shape[1] < n_win * WINDOW:
                skipped.append(key)
                continue
            f = de_features(sig, n_win, args.nfft, args.tapers)
            if args.lds:
                # Smoothed along the window axis, each of the 310 series on its
                # own -- they share the time axis but not their dynamics.
                shape = f.shape
                f = lds_smooth(f.reshape(shape[0], -1), args.lds_q, LDS_V0,
                               LDS_PREDICT_FIRST).reshape(shape)
            out[f"{name}_{key}"] = f
        scipy.io.savemat(os.path.join(out_feat, f"{sid}.mat"), out,
                         do_compression=True)
        note = f"  ({len(skipped)} clips too short: {skipped})" if skipped else ""
        print(f"  subject {sid:2d}: {len(out)} clips{note}", flush=True)
    print(f"\ndone -- run with --data-dir {args.out_dir} --feature {name}")
    return 0




def de_cli():
    raise SystemExit(de_main())


# ==========================================================================
# cov
# ==========================================================================
COV_DOC = """Extract band-wise covariance features, in the shape the DE pipeline uses.

The kill-test (`checks.py screen-covariance`) put the spatial covariance between channels
through D1's probe on D1's windows and it beat DE by +3.73 pp, CI [+1.60, +6.08],
15/20 subjects -- the first representation in this project to clear the rule that
was fixed before the run.  This writes that same representation for the whole
dataset so a model can be trained on it.

Identical to the DE pipeline in every way except what each band keeps:

  * the same 4 s non-overlapping windows, taken from EEG_Preprocessed;
  * the same window COUNT as the release, read from its own de_ arrays, so a
    comparison differs in the features and not in the sample;
  * the same Hanning taper, the same full-800-sample transform, the same band
    edges (fix(f/fs*N), 1-based);
  * the same optional LDS smoothing along the window axis.

DE keeps the diagonal of each band's cross-spectrum -- one number per channel.
This keeps the whole matrix, mapped to its log-Euclidean tangent space: 1,953
numbers per band, 9,765 over five bands, arranged (n_win, 5, 1953) so the model
sees the same five band views it always has.

    python scripts/extract.py cov --data-dir /path/DatasetSEED-VII \
        --out-dir /path/DS-cov800lds --lds
"""

_HERE = os.path.dirname(os.path.abspath(__file__))


#: What a covariance win would be evidence FOR. Two things change at once
#: against DE -- the features describe relations between channels, and the input
#: is thirty times wider -- so each control holds one of them fixed.
#:
#:   project  DE pushed through a fixed random map into the same width. Carries
#:            exactly DE's information, so it isolates the width.
#:   shuffle  channels permuted independently per window BEFORE the covariance,
#:            which leaves each band's eigenvalue spectrum intact and destroys
#:            which channels co-vary. It separates the structure from the sheer
#:            amount of mixing.
CONTROLS = ("none", "project", "shuffle")

#: Ablations of the representation itself, all at the same shape so the model,
#: the grid and the protocol stay fixed and only the content changes.
#:
#:   offdiag  the diagonal -- which IS each band's DE -- set to zero, leaving
#:            only what DE never had. If the gain is the relations between
#:            channels, this keeps it; if it was the diagonal all along, this
#:            removes it.
#:   nolog    the covariance vectorised WITHOUT the matrix logarithm, so the
#:            features live on the curved manifold instead of its tangent
#:            space. Tests whether that step matters or is ceremony.
#:   corr     each band's matrix scaled to a correlation
#:            matrix before shrinkage and the logarithm, so channel power is
#:            gone and only coupling is left.
VARIANTS = ("full", "offdiag", "nolog", "corr")


def projection(n_ch, wide, seed):
    """``(n_ch, wide)`` fixed Gaussian map, identical for every window and
    subject -- a change of basis, not a per-window scramble."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_ch, wide)) / np.sqrt(n_ch)


def apply_variant(cov, vec, variant, n_ch):
    """One ablation of the representation, at the shape the model already takes."""
    if variant in ("full", "corr"):      # corr acts before the logarithm
        return vec
    if variant == "offdiag":
        out = vec.reshape(len(cov), -1).copy()
        out[:, :n_ch] = 0.0          # the diagonal block of the tangent vector
        return out.reshape(vec.shape)
    if variant == "nolog":
        iu = np.triu_indices(n_ch, k=1)
        return np.stack([np.concatenate([np.diag(c), np.sqrt(2.0) * c[iu]])
                         for c in cov]).astype(np.float32).reshape(vec.shape)
    raise ValueError(f"variant {variant!r}: choose from {', '.join(VARIANTS)}")


def keep_only(vec, bands, n_bands=5):
    """Zero every band but the ones named -- zeroed, not dropped, so the model
    keeps its five band views and the arms differ in content alone.  This is the
    same choice the eye-dimension ablation already makes."""
    out = vec.reshape(n_bands, -1).copy()
    for b in range(n_bands):
        if b not in bands:
            out[b] = 0.0
    return out.reshape(vec.shape)


def logm(c):
    """Matrix logarithm of a symmetric positive-definite matrix."""
    w, v = np.linalg.eigh(c)
    return (v * np.log(np.maximum(w, 1e-12))) @ v.T


def inv_sqrtm(c):
    """``C^{-1/2}`` for a symmetric positive-definite matrix."""
    w, v = np.linalg.eigh(c)
    return (v * np.power(np.maximum(w, 1e-12), -0.5)) @ v.T


def whiten(cov, base):
    """``base^{-1/2} C base^{-1/2}`` for every band.

    Re-centring each subject on its own mean is the standard Riemannian
    alignment, and it is what buys the congruence invariance the log-Euclidean
    map at the identity does not have: a change of sensor mixing that acts on
    every window of a subject is divided out here rather than left for the model
    to learn. It uses no labels, and it sees the test subject only through that
    subject's own data -- the same standing this project's per-session
    normaliser already has.
    """
    out = np.empty_like(cov)
    for b in range(cov.shape[0]):
        h = inv_sqrtm(base[b])
        out[b] = h @ cov[b] @ h
    return out


def band_covariances(sig, n_win, shrinkage=SHRINKAGE, control="none", seed=0,
                     window=WINDOW):
    """``(ch, T) -> (n_win, 5, ch, ch)``: the matrices, before any tangent map.

    Split out of ``cov_features`` so a caller that needs a base point can see
    the matrices twice --- once to average them, once to map them --- without
    the tangent step happening in between.
    """
    raw = windows(sig, n_win, window)
    n_ch = sig.shape[0]
    rng = np.random.default_rng(seed) if control == "shuffle" else None
    out = np.empty((n_win, 5, n_ch, n_ch))
    for i, win in enumerate(raw):
        if rng is not None:
            win = win[rng.permutation(n_ch)]
        out[i] = band_covariance(win, shrinkage)
    return out


def log_euclidean_mean(acc, n):
    """``exp(mean log C)`` per band, from an accumulated sum of matrix logs.

    The Karcher mean of the affine-invariant metric has no closed form and needs
    an iteration over every window a subject has; its log-Euclidean counterpart
    is a running sum, which is what makes a base point affordable here. The two
    differ, so name the one used rather than calling it "the geometric mean"
    and leaving a reader to assume the other.
    """
    out = np.empty_like(acc)
    for b in range(acc.shape[0]):
        w, v = np.linalg.eigh(acc[b] / max(n, 1))
        out[b] = (v * np.exp(w)) @ v.T
    return out


def cov_features(sig, n_win, shrinkage=SHRINKAGE, control="none", seed=0,
                 variant="full", bands=None, base=None, window=WINDOW):
    """``(ch, T) -> (n_win, 5, ch (ch + 1) / 2)`` tangent-space covariance.

    Window by window through the kill-test's own functions, so what is written
    here is literally what was measured there.  ``control`` builds one of the
    two arms in CONTROLS instead, at the same shape and width.

    ``base`` re-centres every matrix on that point before the logarithm, which
    turns the map at the identity into the affine-invariant map at ``base``.
    """
    if control not in CONTROLS:
        raise ValueError(f"control {control!r}: choose from {', '.join(CONTROLS)}")
    raw = windows(sig, n_win, window)                  # (n_win, ch, window)
    n_ch = sig.shape[0]
    per_band = n_ch * (n_ch + 1) // 2
    out = np.empty((n_win, 5, per_band), dtype=np.float32)
    if control == "project":
        r = projection(n_ch, per_band, seed)
        for i, win in enumerate(raw):
            out[i] = de_window(win) @ r                # (5, n_ch) @ (n_ch, per_band)
        return out
    rng = np.random.default_rng(seed) if control == "shuffle" else None
    for i, win in enumerate(raw):
        if rng is not None:
            win = win[rng.permutation(n_ch)]
        cov = band_covariance(win, shrinkage, correlation=(variant == "corr"))
        if base is not None:
            cov = whiten(cov, base)
        vec = tangent(cov).reshape(5, per_band)
        vec = apply_variant(cov, vec, variant, n_ch)
        if bands is not None:
            vec = keep_only(vec, bands)
        out[i] = vec
    return out


def cov_channel_keep(drop_arg, montage, channels_arg=""):
    """Indices to keep, or ``None`` when no group was dropped.

    The tag is returned with them so the feature name records the drop: two
    feature sets that differ in their channels must not share a name, or a later
    read would pair rows that were computed from different electrodes.
    """
    if channels_arg.strip():
        if drop_arg.strip():
            sys.exit("--channels and --drop both choose channels; pass one")
        if not montage:
            sys.exit("--channels needs --montage: a .locs file or a text list "
                     "of the recording's channel names")
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "src"))
        from seedvii.montage import channel_names, select_channels
        wanted = [c.strip() for c in channels_arg.split(",") if c.strip()]
        try:
            keep = select_channels(channel_names(montage), wanted)
        except ValueError as exc:
            sys.exit(str(exc))
        return keep, f"ch{len(keep)}"
    if not drop_arg.strip():
        return None, ""
    if not montage:
        sys.exit("--drop needs --montage: channel_62_pos.locs, or a text list "
                 "of the recording's channel names")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "src"))
    from seedvii.montage import channel_names, group_by_rule, keep_channels, load_locs
    groups = [g.strip() for g in drop_arg.split(",") if g.strip()]
    if montage.endswith(".locs"):
        keep = keep_channels(load_locs(montage), groups)
    else:
        # groups by the naming rule, for montages without a .locs.
        names = channel_names(montage)
        gone = {n for g in groups for n in group_by_rule(names, g)}
        keep = [i for i, n in enumerate(names) if n not in gone]
    return keep, "no" + "".join(g[0] for g in sorted(groups))


def cov_main(argv=None):
    ap = argparse.ArgumentParser(description=COV_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None, help="key prefix, default cov800[lds]")
    ap.add_argument("--lds", action="store_true",
                    help="the release's LDS smoothing along the window axis, so the "
                         "arm differs from de800lds in the representation only")
    ap.add_argument("--lds-q", type=float, default=LDS_Q)
    ap.add_argument("--control", default="none", choices=list(CONTROLS),
                    help="build a control arm at the same width instead: 'project' "
                         "carries exactly DE's information (isolates the width), "
                         "'shuffle' permutes channels per window before the "
                         "covariance (isolates which channels co-vary)")
    ap.add_argument("--variant", default="full", choices=list(VARIANTS),
                    help="ablate the representation: 'offdiag' zeroes the diagonal "
                         "(which is DE), 'nolog' skips the tangent-space map")
    ap.add_argument("--bands", default="",
                    help="keep only these bands, 1-5, e.g. --bands 5 for gamma; "
                         "the others are ZEROED so the shape never changes")
    ap.add_argument("--control-seed", type=int, default=0,
                    help="fixes the projection / the per-window permutations")
    ap.add_argument("--tangent-at", default="identity",
                    choices=["identity", "subject"],
                    help="where the tangent space is taken. 'identity' is the "
                         "log-Euclidean map this project reports, which the "
                         "Riemannian primer notes is NOT congruence-invariant. "
                         "'subject' re-centres each subject on its own "
                         "log-Euclidean mean first, which restores that "
                         "invariance and is the standard Riemannian alignment. "
                         "It uses no labels and reads only the subject's own "
                         "data. Note that the diagonal then no longer "
                         "corresponds to that band's DE.")
    ap.add_argument("--window", type=int, default=WINDOW,
                    help=f"samples per window; {WINDOW} is the release's 4 s. "
                         f"A longer one gives every band proportionally more "
                         f"frequency bins -- delta has only 13 at {WINDOW}, "
                         f"which is why a 62x62 matrix there is singular and "
                         f"the shrinkage is load-bearing. It also changes the "
                         f"unit being classified, so a result from it is not "
                         f"comparable with the benchmark's own number.")
    ap.add_argument("--shrinkage", default=str(SHRINKAGE),
                    help="fixed before the kill-test and not swept; changing it here "
                         "would make the features something the kill-test never saw")
    ap.add_argument("--subjects", default="", help="e.g. 1,2,3; default all")
    ap.add_argument("--drop", default="",
                    help="comma list of channel groups to remove BEFORE the "
                         "features are computed: 'frontal' for the electrodes "
                         "blinks and saccades dominate, 'temporal' for the ones "
                         "jaw and neck muscle dominate. Both artifact families "
                         "are locked to the film rather than to the viewer, so "
                         "an effect that survives their removal is not carried "
                         "by them. Needs --montage.")
    ap.add_argument("--channels", default="",
                    help="comma list of channel NAMES to keep, e.g. "
                         "Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2,Cz "
                         "Read against --montage; the "
                         "feature name gains ch<N>.")
    ap.add_argument("--montage", default="",
                    help="channel_62_pos.locs; the channel order of the drop "
                         "is read from it rather than hard-coded")
    ap.add_argument("--last-seconds", type=float, default=0.0,
                    help="keep only the last N s of each clip before windowing "
                         "; the window count then comes from the "
                         "cropped signal and the name gains l<N>")

    ap.add_argument("--align-last", type=float, default=0.0,
                    help="keep the whole clip but trim its head so the window "
                         "grid matches that of --last-seconds N; the name "
                         "gains g<N>")

    args = ap.parse_args(argv)

    if args.last_seconds and args.align_last:
        sys.exit("--last-seconds and --align-last are exclusive")
    tag = {"none": "", "project": "proj", "shuffle": "shuf"}[args.control]
    bands = None
    if args.bands.strip():
        bands = {int(x) - 1 for x in args.bands.split(",") if x.strip()}
        bad = [b + 1 for b in bands if not 0 <= b < 5]
        if bad:
            sys.exit(f"--bands {bad}: bands are numbered 1-5")
        tag += "b" + "".join(str(b + 1) for b in sorted(bands))
    if args.variant != "full":
        tag += args.variant
    if args.variant == "corr" and (args.tangent_at != "identity"
                                   or args.control != "none"):
        sys.exit("--variant corr is defined at the identity, without a control")
    keep, drop_tag = cov_channel_keep(args.drop, args.montage, args.channels)
    tag += drop_tag + crop_tag(args.last_seconds) + align_tag(args.align_last)
    if args.tangent_at != "identity":
        tag += "at" + args.tangent_at[:4]
    if args.window != WINDOW:
        tag += f"w{args.window}"
    if args.shrinkage != str(SHRINKAGE):
        tag += "sh" + args.shrinkage.replace(".", "")
    name = args.name or f"cov800{tag}{'lds' if args.lds else ''}"
    out_feat = os.path.join(args.out_dir, "EEG_Features")
    os.makedirs(out_feat, exist_ok=True)
    # SEED-VII ships eye features and they are linked, never copied. A dataset
    # without them (FACED, EmoEEG-MC, converted by scripts/convert.py) is
    # EEG-only, and the runner refuses any arm that would read the eye.
    src_feat = os.path.join(args.data_dir, "EYE_Features")
    link = os.path.join(args.out_dir, "EYE_Features")
    if os.path.isdir(src_feat):
        if not os.path.exists(link):
            os.symlink(os.path.abspath(src_feat), link)
            print(f"symlinked EYE_Features -> {os.path.abspath(src_feat)}")
    else:
        print("no EYE_Features: EEG-only dataset, nothing to link")
    # The intensity index lives beside the raw recordings, and the runner looks
    # for it under whatever --data-dir it was given -- which is this feature
    # directory, not the dataset. Linking it here is the same move EYE_Features
    # already needed, and without it --min-intensity fails per job with a
    # FileNotFoundError that names a path nobody chose.
    idx = os.path.join(args.data_dir, "prepared_release")
    if os.path.isdir(idx) and not os.path.exists(os.path.join(args.out_dir,
                                                              "prepared_release")):
        os.symlink(os.path.abspath(idx),
                   os.path.join(args.out_dir, "prepared_release"))
        print(f"symlinked prepared_release -> {os.path.abspath(idx)}")
    # The feature NAME is assembled here and has now been mistyped twice in a
    # runner script -- de800ldsnof against de800noflds, and cov800atsubjlds
    # against cov800atsublds. Both times extraction succeeded and the run
    # loaded nothing. Writing it down ends the guessing: a runner reads this
    # file instead of rebuilding the name from the flags.
    with open(os.path.join(args.out_dir, "FEATURE"), "w") as fh:
        fh.write(name + "\n")

    ids = ([int(x) for x in args.subjects.split(",") if x.strip()]
           or subject_ids(args.data_dir))
    shrink = ("oas" if args.shrinkage == "oas" else float(args.shrinkage))
    if args.window != WINDOW:
        print(f"  !! window {args.window} is not the release's {WINDOW}: the "
              f"unit being\n  !! classified changes, so this arm is not "
              f"comparable with the benchmark.")
    print(f"feature {name!r}   tangent at {args.tangent_at}   window {args.window}   "
          f"control={args.control}   shrinkage={args.shrinkage}   "
          f"{f'LDS q={args.lds_q:g}' if args.lds else 'unsmoothed'}   "
          f"{len(ids)} subjects")

    for sid in ids:
        prep = scipy.io.loadmat(os.path.join(args.data_dir,
                                             "EEG_Preprocessed", f"{sid}.mat"))
        # The released features fix SEED-VII's window counts. A converted
        # dataset has none, and the count then comes from the signal itself.
        ref_path = os.path.join(args.data_dir, "EEG_Features", f"{sid}.mat")
        ref = scipy.io.loadmat(ref_path) if os.path.exists(ref_path) else {}
        keys = sorted((k for k in prep if not k.startswith("__")), key=int)

        def prepared(key):
            """``(signal, n_win)`` or ``None`` when the clip is too short."""
            sig = prep[key]
            if keep is not None:
                sig = sig[keep]
            if args.last_seconds or args.align_last:
                sig = (last_seconds(sig, args.last_seconds) if args.last_seconds
                       else align_last(sig, args.align_last, args.window))
                if sig is None:
                    return None
                n_win = sig.shape[1] // args.window
            elif args.window != WINDOW:
                # The release's window count cannot be reused at another
                # length; the count comes from the signal itself, and the eye
                # features no longer line up window for window. Every arm using
                # this is EEG-only, where the eye is not read at all.
                n_win = sig.shape[1] // args.window
            else:
                want = ref.get(f"de_{key}")
                n_win = (want.shape[0] if want is not None
                         else sig.shape[1] // args.window)
            return (sig, n_win) if sig.shape[1] >= n_win * args.window else None

        base = None
        if args.tangent_at == "subject":
            # First pass: the base point, from this subject's own windows only.
            # The same per-clip seed is used in both passes, so under --control
            # shuffle the matrices averaged here are the matrices mapped below.
            acc, n_seen = None, 0
            for key in keys:
                got = prepared(key)
                if got is None:
                    continue
                covs = band_covariances(got[0], got[1], shrink,
                                        args.control,
                                        args.control_seed + 1000 * sid + int(key),
                                        args.window)
                if acc is None:
                    acc = np.zeros(covs.shape[1:], dtype=np.float64)
                for w in covs:
                    for b in range(w.shape[0]):
                        acc[b] += logm(w[b])
                    n_seen += 1
            if acc is None:
                print(f"  subject {sid:2d}: no usable clip for a base point")
                continue
            base = log_euclidean_mean(acc, n_seen)

        out, skipped = {}, []
        for key in keys:
            got = prepared(key)
            if got is None:
                skipped.append(key)
                continue
            sig, n_win = got
            # One generator per clip, advanced window by window: reproducible
            # and independent between clips.
            f = cov_features(sig, n_win, shrink, args.control,
                             args.control_seed + 1000 * sid + int(key),
                             args.variant, bands, base, args.window)
            if args.lds:
                shape = f.shape
                f = lds_smooth(f.reshape(shape[0], -1).astype(np.float64),
                               args.lds_q, LDS_V0,
                               LDS_PREDICT_FIRST).reshape(shape).astype(np.float32)
            out[f"{name}_{key}"] = f
        scipy.io.savemat(os.path.join(out_feat, f"{sid}.mat"), out,
                         do_compression=True)
        note = f"  ({len(skipped)} clips too short: {skipped})" if skipped else ""
        print(f"  subject {sid:2d}: {len(out)} clips{note}", flush=True)
    print(f"\ndone -- run with --data-dir {args.out_dir} --feature {name}")




def cov_cli():
    raise SystemExit(cov_main())


COMMANDS = {
    "de": de_cli,
    "cov": cov_cli,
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
