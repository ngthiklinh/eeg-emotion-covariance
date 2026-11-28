"""Amendment A8, descriptive part: how the three datasets differ, no training.

Per dataset it reports the counts the design fixes (subjects, channels, clips,
windows per clip and per subject) and, per band, the effective rank of the
spatial covariance: for each subject the band matrices of all 4 s windows are
averaged WITHOUT shrinkage, and the effective rank is exp of the entropy of the
normalised eigenvalues (Roy and Vetterli's definition). Divided by the channel
count it reads 1 when every direction carries equal power and falls when
preprocessing (independent component removal, common average reference)
leaves fewer independent directions. Reported, never tested.

Usage: python scripts/dataset_profile.py --data-dir DIR --name NAME --out FILE
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.io

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_cov import band_covariances  # noqa: E402
from extract_de import subject_ids  # noqa: E402
from verify_de import WINDOW  # noqa: E402


def effective_rank(c):
    """exp(H(p)), p the eigenvalues of symmetric ``c`` normalised to sum 1."""
    lam = np.clip(np.linalg.eigvalsh(c), 0.0, None)
    p = lam / lam.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def profile_subject(prep):
    """``{clip: (ch, T)}`` -> windows per clip and per-band effective rank."""
    acc, n, wins = None, 0, []
    for key in sorted((k for k in prep if not k.startswith("__")), key=int):
        sig = prep[key]
        n_win = sig.shape[1] // WINDOW
        wins.append(n_win)
        if n_win == 0:
            continue
        c = band_covariances(sig, n_win, shrinkage=0.0).sum(0)   # (5, ch, ch)
        acc = c if acc is None else acc + c
        n += n_win
    mean = acc / n
    return wins, [effective_rank(mean[b]) for b in range(mean.shape[0])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="has EEG_Preprocessed/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", default="", help="e.g. 1,2,3; default all")
    args = ap.parse_args(argv)
    ids = ([int(x) for x in args.subjects.split(",") if x.strip()]
           or subject_ids(args.data_dir))
    rows = []
    for sid in ids:
        prep = scipy.io.loadmat(os.path.join(args.data_dir, "EEG_Preprocessed",
                                             f"{sid}.mat"))
        n_ch = next(v for k, v in prep.items() if not k.startswith("__")).shape[0]
        wins, er = profile_subject(prep)
        rows.append({"subject": sid, "n_ch": n_ch, "clips": len(wins),
                     "windows": int(sum(wins)), "windows_per_clip": wins,
                     "eff_rank": er})
        print(f"  {args.name} subject {sid}: {len(wins)} clips, {sum(wins)} windows, "
              f"eff. rank {np.round(er, 1).tolist()} of {n_ch}", flush=True)
    er = np.array([r["eff_rank"] for r in rows])
    n_ch = rows[0]["n_ch"]
    per_clip = np.concatenate([r["windows_per_clip"] for r in rows])
    summary = {
        "dataset": args.name, "subjects": len(rows), "channels": n_ch,
        "clips_per_subject": int(np.median([r["clips"] for r in rows])),
        "windows_per_clip_median": float(np.median(per_clip)),
        "windows_per_subject_median": float(np.median([r["windows"] for r in rows])),
        "eff_rank_median_by_band": np.median(er, 0).round(2).tolist(),
        "eff_rank_over_channels_by_band": (np.median(er, 0) / n_ch).round(3).tolist(),
        "rows": rows,
    }
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
