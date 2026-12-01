"""Covariance minus DE with the film as the unit, in the matched cells.

Post hoc, 2026-12-01, not part of any amendment: a review asked whether the
gain on withheld clips is carried by a few films. The paper's intervals
resample subjects; every subject watched the same films, so a gain that came
from a handful of clips could still give a narrow interval over subjects.

In a matched-cell round each test clip is the only clip of its emotion, so row
c of the confusion matrix is that clip's windows. That recovers accuracy per
(subject, clip, seed) from rows already on disk. Rounds that test two clips of
one emotion cannot be split and are skipped (counted). Only rounds complete for
both cells in BOTH directories are used, as in read_gap.py.

Reported per cell (S3p, S4):
  * the paper's number, rebuilt from the same rows as a check (each subject the
    mean of its row accuracies);
  * the clip-weighted gain: per clip, the mean over subjects of each subject's
    accuracy on that clip, covariance minus DE, averaged with every clip
    weighted equally; interval by resampling clips; Wilcoxon over clips;
  * the share of clips on which covariance is higher;
  * leave one clip out: the smallest and largest clip-weighted gain when any
    single clip is dropped, and which clip gives the smallest;
  * a two-way interval: subjects and clips resampled independently.

    python scripts/read_clip_gain.py DE_DIR COV_DIR --dataset seedvii [--json OUT]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_gap import complete_rounds, load  # noqa: E402
from seedvii.datasets import get_spec  # noqa: E402
from seedvii.stats import bootstrap_ci, paired_test  # noqa: E402

N_BOOT = 10_000


def clip_table(rows, cell, rounds, clip_label):
    """``{(subject, clip): accuracy}`` (seeds averaged) and the skipped count."""
    acc, skipped = defaultdict(list), 0
    for r in rows:
        if r["cell"] != cell or r["round"] not in rounds:
            continue
        by_cls = defaultdict(list)
        for c in r["test_clips"]:
            by_cls[clip_label[int(c)]].append(int(c))
        if any(len(v) > 1 for v in by_cls.values()):
            skipped += 1
            continue
        conf = r["confusion"]
        conf = json.loads(conf) if isinstance(conf, str) else conf
        for cls, (clip,) in by_cls.items():
            n = sum(conf[cls])
            if n:
                acc[(r["test_subject"], clip)].append(conf[cls][cls] / n)
    return {k: float(np.mean(v)) for k, v in acc.items()}, skipped


def paper_number(rows, cell, rounds):
    bag = defaultdict(list)
    for r in rows:
        if r["cell"] == cell and r["round"] in rounds:
            bag[r["test_subject"]].append(r["accuracy"])
    return {s: float(np.mean(v)) for s, v in bag.items()}


def two_way_ci(D, seed=0):
    """Mean of a subjects x clips matrix (NaN = missing), both axes resampled."""
    rng = np.random.default_rng(seed)
    ns, nc = D.shape
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        si = rng.integers(0, ns, ns)
        ci = rng.integers(0, nc, nc)
        out[b] = np.nanmean(D[np.ix_(si, ci)])
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def read(de_dir, cov_dir, dataset):
    spec = get_spec(dataset)
    rd, rc = load(de_dir), load(cov_dir)
    rounds = sorted(set(complete_rounds(rd)[0]) & set(complete_rounds(rc)[0]))
    res = {"dataset": dataset, "rounds": rounds}
    for cell in ("S3p", "S4"):
        td, sk_d = clip_table(rd, cell, rounds, spec.clip_label)
        tc, sk_c = clip_table(rc, cell, rounds, spec.clip_label)
        keys = sorted(set(td) & set(tc))
        subjects = sorted({s for s, _ in keys})
        clips = sorted({c for _, c in keys})
        D = np.full((len(subjects), len(clips)), np.nan)
        si = {s: i for i, s in enumerate(subjects)}
        ci = {c: i for i, c in enumerate(clips)}
        for s, c in keys:
            D[si[s], ci[c]] = 100 * (tc[(s, c)] - td[(s, c)])
        de_clip = np.array([np.mean([td[(s, c)] for s in subjects if (s, c) in td])
                            for c in clips]) * 100
        cov_clip = np.array([np.mean([tc[(s, c)] for s in subjects if (s, c) in tc])
                             for c in clips]) * 100
        d_clip = cov_clip - de_clip
        lo, hi = bootstrap_ci(d_clip)
        loo = np.array([np.delete(d_clip, i).mean() for i in range(len(clips))])
        pd_, pc_ = paper_number(rd, cell, rounds), paper_number(rc, cell, rounds)
        ps = sorted(set(pd_) & set(pc_))
        res[cell] = {
            "paper_gain": 100 * float(np.mean([pc_[s] - pd_[s] for s in ps])),
            "n_subjects": len(subjects), "n_clips": len(clips),
            "skipped_rounds": sk_d + sk_c,
            "clip_weighted": {"de": float(de_clip.mean()), "cov": float(cov_clip.mean()),
                              "gain": float(d_clip.mean()), "ci": [lo, hi],
                              "p": paired_test(cov_clip, de_clip)["p"]},
            "clips_cov_higher": int((d_clip > 0).sum()),
            "leave_one_out": {"min": float(loo.min()), "max": float(loo.max()),
                              "min_drops_clip": int(clips[int(loo.argmin())]),
                              "that_clip_gain": float(d_clip[int(loo.argmin())])},
            "two_way": {"gain": float(np.nanmean(D)), "ci": list(two_way_ci(D))},
            "per_clip": {int(c): [float(a), float(b)] for c, a, b in
                         zip(clips, de_clip, cov_clip)},
        }
    return res


def show(res):
    print(f"== {res['dataset']}  rounds {res['rounds']}")
    for cell in ("S3p", "S4"):
        r = res[cell]
        cw, tw, lo = r["clip_weighted"], r["two_way"], r["leave_one_out"]
        print(f"  {cell}: paper-style gain {r['paper_gain']:+.2f} "
              f"({r['n_subjects']} subjects, {r['n_clips']} clips, "
              f"{r['skipped_rounds']} rows skipped)")
        print(f"    clip-weighted  DE {cw['de']:.2f}  cov {cw['cov']:.2f}  "
              f"gain {cw['gain']:+.2f} [{cw['ci'][0]:+.2f}, {cw['ci'][1]:+.2f}]  "
              f"p = {cw['p']:.2g}")
        print(f"    cov higher on {r['clips_cov_higher']} of {r['n_clips']} clips")
        print(f"    leave one clip out: {lo['min']:+.2f} to {lo['max']:+.2f} "
              f"(min drops clip {lo['min_drops_clip']}, its gain "
              f"{lo['that_clip_gain']:+.2f})")
        print(f"    subjects and clips resampled: {tw['gain']:+.2f} "
              f"[{tw['ci'][0]:+.2f}, {tw['ci'][1]:+.2f}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("de_dir")
    ap.add_argument("cov_dir")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--json", help="write the full result here")
    a = ap.parse_args(argv)
    res = read(a.de_dir, a.cov_dir, a.dataset)
    show(res)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
