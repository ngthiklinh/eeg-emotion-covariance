"""FACED Processed_data/subXXX.pkl -> the SEED-VII on-disk layout at 200 Hz.

Input (data descriptor, Data Records; Readme.md on Synapse syn50614194):
28 clips x 32 electrodes x 7500 samples, the last 30 s of each clip at 250 Hz,
already band-passed 0.05-47 Hz, ICA-cleaned and common-average referenced,
clips in the clip-index order of Stimuli_info.xlsx.

Output: EEG_Preprocessed/{sid}.mat, keys "1".."28", each (30, 6000) at 200 Hz,
so extract_de.py and extract_cov.py run on it unchanged, with the same
800-sample window and band edges as SEED-VII. Resampling (4/5, polyphase,
anti-aliased) is the one step SEED-VII did not need; the 47 Hz content sits
below the new 100 Hz Nyquist. The last two rows are HEOR/HEOL, which
Electrode_Location.xlsx says were attached to the mastoids (A1/A2 in cohort 1):
reference sites, not scalp, so they are dropped. docs/port/DATA_FACTS.md.

sid = original number + 1 (sub000 -> 1), recorded in SUBJECTS.tsv.

Run with python -I: this unpickles downloaded files.
"""
import argparse
import os
import pickle
import re
import sys

import numpy as np
import scipy.io
from scipy.signal import resample_poly

N_CLIPS, N_ROWS, N_SAMPLES = 28, 32, 7500
#: Electrode_Location.xlsx, second-cohort order (which pre-processing applied
#: to both cohorts): rows 31-32 (1-based) are HEOR/HEOL on the mastoids.
MASTOID_ROWS = (30, 31)
KEEP = [r for r in range(N_ROWS) if r not in MASTOID_ROWS]


def convert(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (N_CLIPS, N_ROWS, N_SAMPLES):
        raise ValueError(f"expected {(N_CLIPS, N_ROWS, N_SAMPLES)}, got {arr.shape}")
    return {str(c + 1): resample_poly(arr[c, KEEP, :], 4, 5, axis=1)
            for c in range(N_CLIPS)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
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


if __name__ == "__main__":
    sys.exit(main())
