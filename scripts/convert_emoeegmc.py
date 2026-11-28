"""EmoEEG-MC derivatives/*_reorder.npy (video context) -> the SEED-VII layout.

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
pattern is a recursive glob. docs/port/DATA_FACTS.md.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import scipy.io

N_VIDS, N_CH, N_SAMPLES = 21, 64, 6000


def to_vid_ch_t(a):
    """Find the axis order from the sizes: the release is (chn, vid, T), the
    authors' fea_de.py transposes to (vid, chn, T)."""
    if a.ndim != 3 or sorted(a.shape) != sorted((N_VIDS, N_CH, N_SAMPLES)):
        raise ValueError(f"expected axes of {N_VIDS}, {N_CH}, {N_SAMPLES}; got {a.shape}")
    return np.transpose(a, (a.shape.index(N_VIDS), a.shape.index(N_CH),
                            a.shape.index(N_SAMPLES)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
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


if __name__ == "__main__":
    sys.exit(main())
