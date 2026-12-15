"""Convert the FACED and EmoEEG-MC releases to the harness layout.

Usage: python scripts/convert.py <command> [args]

Commands:
  faced         FACED Processed_data/subXXX.pkl -> the SEED-VII on-disk layout at 200 Hz.
  emoeegmc      EmoEEG-MC derivatives/*_reorder.npy (video context) -> the SEED-VII layout.
"""
import argparse
import glob
import numpy as np
import os
import pickle
import re
import scipy.io
import sys
from scipy.signal import resample_poly

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
sys.path.insert(0, _HERE)




# ==========================================================================
# faced
# ==========================================================================
FACED_DOC = """FACED Processed_data/subXXX.pkl -> the SEED-VII on-disk layout at 200 Hz.

Input (data descriptor, Data Records; Readme.md on Synapse syn50614194):
28 clips x 32 electrodes x 7500 samples, the last 30 s of each clip at 250 Hz,
already band-passed 0.05-47 Hz, ICA-cleaned and common-average referenced,
clips in the clip-index order of Stimuli_info.xlsx.

Output: EEG_Preprocessed/{sid}.mat, keys "1".."28", each (30, 6000) at 200 Hz,
so `extract.py de` and `extract.py cov` run on it unchanged, with the same
800-sample window and band edges as SEED-VII. Resampling (4/5, polyphase,
anti-aliased) is the one step SEED-VII did not need; the 47 Hz content sits
below the new 100 Hz Nyquist. The last two rows are HEOR/HEOL, which
Electrode_Location.xlsx says were attached to the mastoids (A1/A2 in cohort 1):
reference sites, not scalp, so they are dropped.

sid = original number + 1 (sub000 -> 1), recorded in SUBJECTS.tsv.

Run with python -I: this unpickles downloaded files.
"""

N_CLIPS, N_ROWS, faced_N_SAMPLES = 28, 32, 7500
#: Electrode_Location.xlsx, second-cohort order (which pre-processing applied
#: to both cohorts): rows 31-32 (1-based) are HEOR/HEOL on the mastoids.
MASTOID_ROWS = (30, 31)
KEEP = [r for r in range(N_ROWS) if r not in MASTOID_ROWS]


def convert(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (N_CLIPS, N_ROWS, faced_N_SAMPLES):
        raise ValueError(f"expected {(N_CLIPS, N_ROWS, faced_N_SAMPLES)}, got {arr.shape}")
    return {str(c + 1): resample_poly(arr[c, KEEP, :], 4, 5, axis=1)
            for c in range(N_CLIPS)}


def faced_main(argv=None):
    ap = argparse.ArgumentParser(description=FACED_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the Processed_data directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "EEG_Preprocessed"), exist_ok=True)
    files = sorted(f for f in os.listdir(a.src) if re.fullmatch(r"sub\d{3}\.pkl", f))
    if not files:
        sys.exit(f"no subXXX.pkl under {a.src}")
    lines = ["sid\toriginal"]
    for f in files:
        sid = int(f[3:6]) + 1
        with open(os.path.join(a.src, f), "rb") as fh:
            arr = pickle.load(fh, encoding="iso-8859-1")
        scipy.io.savemat(os.path.join(a.out, "EEG_Preprocessed", f"{sid}.mat"),
                         convert(arr), do_compression=True)
        lines.append(f"{sid}\t{f[:-4]}")
        print(f"  {f} -> {sid}.mat", flush=True)
    with open(os.path.join(a.out, "SUBJECTS.tsv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"done: {len(files)} subjects -> {a.out}")
    return 0




def faced_cli():
    sys.exit(faced_main())


# ==========================================================================
# emoeegmc
# ==========================================================================
EMO_DOC = """EmoEEG-MC derivatives/*_reorder.npy (video context) -> the SEED-VII layout.

Input (dataset README, "Guide for labels"; data descriptor, Usage Notes): per
subject, the 21 video trials after band-pass, bad-channel interpolation, ICA
and common average reference, reordered sad-dis-fear-neu-joy-ten-ins so that
trial k is the same material for every subject; the last 30 s of each video at
200 Hz, 64 channels. Already 200 Hz, so no resampling.

Output: EEG_Preprocessed/{sid}.mat, keys "1".."21", each (64, 6000).

Subjects without all 21 video trials (README: sub-55, 57, 59, 60) are skipped
and listed in SKIPPED.tsv: which reordered positions are missing cannot be read
off a shorter array, and a partial subject would unbalance every round.
sub-55..60 sit one level higher than the rest (no eeg/ folder), so the default
pattern is a recursive glob.
"""

N_VIDS, N_CH, emo_N_SAMPLES = 21, 64, 6000


def to_vid_ch_t(a):
    """Find the axis order from the sizes: the release is (chn, vid, T), the
    authors' fea_de.py transposes to (vid, chn, T)."""
    if a.ndim != 3 or sorted(a.shape) != sorted((N_VIDS, N_CH, emo_N_SAMPLES)):
        raise ValueError(f"expected axes of {N_VIDS}, {N_CH}, {emo_N_SAMPLES}; got {a.shape}")
    return np.transpose(a, (a.shape.index(N_VIDS), a.shape.index(N_CH),
                            a.shape.index(emo_N_SAMPLES)))


def emo_main(argv=None):
    ap = argparse.ArgumentParser(description=EMO_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the derivatives directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pattern", default="sub-*/ses-vid/**/*_reorder.npy",
                    help="recursive glob below --src")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "EEG_Preprocessed"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, a.pattern), recursive=True))
    if not files:
        sys.exit(f"no file matches {a.pattern} under {a.src}")
    lines, skipped = ["sid\toriginal"], []
    for f in files:
        m = re.search(r"sub-(\d+)", os.path.relpath(f, a.src))
        sid = int(m.group(1))
        arr = np.load(f, allow_pickle=False)
        try:
            x = to_vid_ch_t(arr).astype(np.float64)
        except ValueError:
            skipped.append(f"sub-{m.group(1)}\t{arr.shape}")
            print(f"  SKIP sub-{m.group(1)}: shape {arr.shape}, not all {N_VIDS} trials",
                  flush=True)
            continue
        scipy.io.savemat(os.path.join(a.out, "EEG_Preprocessed", f"{sid}.mat"),
                         {str(k + 1): x[k] for k in range(N_VIDS)}, do_compression=True)
        lines.append(f"{sid}\tsub-{m.group(1)}")
        print(f"  {os.path.basename(f)} -> {sid}.mat", flush=True)
    with open(os.path.join(a.out, "SUBJECTS.tsv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if skipped:
        with open(os.path.join(a.out, "SKIPPED.tsv"), "w") as fh:
            fh.write("\n".join(skipped) + "\n")
    print(f"done: {len(lines) - 1} subjects, {len(skipped)} skipped -> {a.out}")
    return 0




def emo_cli():
    sys.exit(emo_main())


COMMANDS = {
    "faced": faced_cli,
    "emoeegmc": emo_cli,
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
