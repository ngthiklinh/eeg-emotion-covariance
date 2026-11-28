"""Rebuild the DE features from EEG_Preprocessed, with the window length as a knob.

verify_de.py reproduced the released arrays to r = +0.999999, per band, on every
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
import argparse
import os
import sys

import numpy as np
import scipy.io

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from verify_de import BANDS, FS, WINDOW, de_seed, matlab_hanning, windows  # noqa: E402
from verify_lds import lds_smooth  # noqa: E402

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

    ``drop_tag`` goes BEFORE the lds suffix, matching extract_cov.py. The two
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

    Amendment A8 (docs/port/PREREG.md): FACED and EmoEEG-MC release the last
    30 s of each clip, SEED-VII the whole clip. Cropping SEED-VII the same way,
    BEFORE windowing and smoothing, gives it their amount of signal per clip.
    """
    n = int(round(seconds * FS))
    return sig[:, -n:] if sig.shape[1] >= n else None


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


def channel_keep(drop_arg, montage, channels_arg=""):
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
        # Amendment A2: groups by the naming rule, for montages without a .locs.
        names = channel_names(montage)
        gone = {n for g in groups for n in group_by_rule(names, g)}
        keep = [i for i, n in enumerate(names) if n not in gone]
    return keep, "no" + "".join(g[0] for g in sorted(groups))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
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
                         "Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2,Cz (amendment A1, "
                         "docs/port/PREREG.md). Read against --montage; the "
                         "feature name gains ch<N>.")
    ap.add_argument("--montage", default="",
                    help="channel_62_pos.locs; the channel order of the drop "
                         "is read from it rather than hard-coded")
    ap.add_argument("--last-seconds", type=float, default=0.0,
                    help="keep only the last N s of each clip before windowing "
                         "(amendment A8); the window count then comes from the "
                         "cropped signal and the name gains l<N>")

    args = ap.parse_args(argv)

    if args.lds_q != LDS_Q and not args.lds:
        sys.exit("--lds-q only means something with --lds")

    if args.nfft > WINDOW:
        sys.exit(f"--nfft cannot exceed the {WINDOW}-sample window")
    keep, drop_tag = channel_keep(args.drop, args.montage, args.channels)
    drop_tag += crop_tag(args.last_seconds)
    name = (args.name
            or feature_name(args.nfft, args.lds, args.lds_q, args.tapers, drop_tag))
    out_feat = os.path.join(args.out_dir, "EEG_Features")
    os.makedirs(out_feat, exist_ok=True)
    # SEED-VII ships eye features and they are linked, never copied. A dataset
    # without them (FACED, EmoEEG-MC, converted by scripts/convert_*.py) is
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
            if args.last_seconds:
                sig = last_seconds(sig, args.last_seconds)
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


if __name__ == "__main__":
    raise SystemExit(main())
