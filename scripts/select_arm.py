"""Choose among feature variants WITHOUT tuning on the test set.  No GPU.

Once the goal is "raise the number", every extra variant tried is another draw,
and taking whichever arm has the highest TEST accuracy reports the luckiest
draw.  With several arms within a point or two of each other, that alone can
manufacture an improvement that is not there.

So the choice across arms is made the way each arm already chooses its own
configuration: by inner-validation.  Within an arm, the configuration with the
highest mean inner-validation score (best_val) is picked and its test accuracy
is that arm's number -- the estimator read_repro calls 'inner-val select'.
Across arms, the one with the highest of those validation scores is selected,
and its test accuracy is compared, paired over subjects, with the baseline
(the first directory given).

Every arm's test number is still printed, and the arm with the best TEST number
is flagged when it differs from the validation choice -- as a warning, never as
the answer.

    python scripts/select_arm.py results/win800lds results/q3em4 results/mt5
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from seedvii.config import HP_GRIDS, hp_grid, hp_key  # noqa: E402
from seedvii.metrics import METRICS, metric_value  # noqa: E402
from seedvii.stats import paired_test  # noqa: E402


def grid_configs(name):
    """The configuration keys of one hyper-parameter grid.

    A results directory can hold more than one grid: --hp-grid wide appends its
    18 configurations to the paper's 18 in the SAME directory, because the ids
    of positions 0-17 are unchanged.  A claim made on the paper's own grid then
    has to be read from those 18 alone, or the arm has searched a larger space
    than the baseline it is compared with.
    """
    return {hp_key(h) for h in hp_grid(name)}


def load(d, cell):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("cell") == cell and "accuracy" in r and not r.get("error"):
                    rows.append(r)
    return rows


def summarise(rows, metric="accuracy", configs=None):
    """The inner-validation-selected configuration of one arm.

    Returns ``(val_score, config, test_mean_pct, per_subject_pct)`` or ``None``
    when no row carries a finite ``best_val`` -- a run made with
    --select-metric final holds out no validation data and cannot be chosen
    this way at all.  Seeds AND ROUNDS are averaged within a subject before
    subjects are averaged, so neither a subject with more seeds nor a cell with
    twelve rounds per subject weighs more than one with one.

    ``metric`` is read through seedvii.metrics, so ``eeg_accuracy`` puts a
    multimodal arm's eye-withheld score on the same footing as an EEG-only
    arm. A row that cannot answer the metric is left out, never read as its
    multimodal score.

    ``configs`` restricts the choice to one grid's configuration keys (see
    ``grid_configs``); by default every configuration present is a candidate.
    """
    by_cfg = defaultdict(list)
    for r in rows:
        p = r["job_id"].split("|")
        v = metric_value(r, metric)
        if v is None:
            continue
        if configs is not None and p[4] not in configs:
            continue
        # Keyed on the SUBJECT, not on p[2], the fold. In the benchmark cell
        # those are the same thing; in the matched cells a fold is a (round,
        # subject) pair, so p[2] gave 240 keys for 20 people and paired the
        # test over folds. The point estimate survives that, but the interval
        # does not: twelve rounds of one subject are not twelve independent
        # observations, and the printed CI came out narrower than read_arm's on
        # the same comparison (+13.98 [+12.42, +15.52] against [+11.62,
        # +16.42]). Nothing quoted in the paper came from this path, but it
        # misled a reading of it.
        # r["test_subject"] where it exists, the fold key otherwise. Rows the
        # runner writes always carry the subject; synthetic rows in the tests
        # and rows predating the field do not, and raising on them would make
        # this reader unusable on any of that. Where the field is missing the
        # fold key is the old behaviour, which is correct in the benchmark cell
        # -- there a fold IS a subject.
        unit = r.get("test_subject", p[2])
        by_cfg[p[4]].append((unit, r.get("best_val"), float(v)))
    best = None
    for cfg, items in sorted(by_cfg.items()):
        vals = [v for _, v, _ in items if v is not None and np.isfinite(v)]
        if not vals:
            continue
        score = float(np.mean(vals))
        if best is None or score > best[0]:
            best = (score, cfg)
    if best is None:
        return None
    score, cfg = best
    subj = defaultdict(list)
    for s, _, acc in by_cfg[cfg]:
        subj[s].append(acc)
    per = {s: 100.0 * float(np.mean(v)) for s, v in subj.items()}
    return score, cfg, float(np.mean(list(per.values()))), per


def choose(dirs, cell="S3", min_subjects=20, metric="accuracy", configs=None):
    """One record per arm plus the validation winner and the test winner."""
    arms = []
    for d in dirs:
        rows = load(d, cell)
        name = os.path.basename(os.path.normpath(d))
        # The choice is made on best_val, which each run scored on its OWN
        # modality. Under an EEG-only metric a multimodal arm's best_val was
        # still scored with the eye, so it would win the choice on the eye
        # while being tested without it -- which is how md_maet (val 0.48)
        # was once chosen over EEG-only arms (val ~0.43) with the lowest
        # EEG-only test number of the four.
        if metric.startswith("eeg_") and any(r.get("modality") != "eeg" for r in rows):
            arms.append({"name": name, "dir": d, "usable": False,
                         "why": "its validation score was taken with the eye; "
                                "an EEG-only choice cannot rest on it"})
            continue
        s = summarise(rows, metric, configs)
        if s is None:
            arms.append({"name": name, "dir": d, "usable": False,
                         "why": "no finite best_val or no rows carrying the metric"})
            continue
        val, cfg, test, per = s
        ok = len(per) >= min_subjects
        arms.append({"name": name, "dir": d, "usable": ok, "val": val, "cfg": cfg,
                     "test": test, "per": per, "n": len(per),
                     "why": "" if ok else f"only {len(per)} subjects"})
    live = [a for a in arms if a["usable"]]
    by_val = max(live, key=lambda a: a["val"]) if live else None
    by_test = max(live, key=lambda a: a["test"]) if live else None
    return arms, by_val, by_test


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="the FIRST directory is the baseline")
    ap.add_argument("--cell", default="S3")
    ap.add_argument("--min-subjects", type=int, default=20)
    ap.add_argument("--metric", default="accuracy", choices=METRICS,
                    help="eeg_accuracy scores a multimodal arm with the eye withheld, "
                         "so it can be chosen against EEG-only arms")
    ap.add_argument("--hp-grid", default=None, choices=list(HP_GRIDS),
                    help="restrict every arm to this grid's configurations. One "
                         "directory can hold both grids, so a claim on the paper's "
                         "own 18 needs 'paper' here. Default: every configuration "
                         "present in each directory.")
    args = ap.parse_args(argv)

    configs = grid_configs(args.hp_grid) if args.hp_grid else None
    arms, by_val, by_test = choose(args.dirs, args.cell, args.min_subjects,
                                   args.metric, configs)
    print(f"cell {args.cell}   metric {args.metric}   "
          f"each arm's number = its inner-val-selected config\n")
    print(f"  {'arm':22s} {'val (chon)':>10s} {'test %':>8s}  {'n':>3s}  config")
    for a in sorted(arms, key=lambda a: -a.get("val", -1)):
        if not a["usable"]:
            print(f"  {a['name']:22s} {'--':>10s} {'--':>8s}       ({a['why']})")
            continue
        mark = ""
        if a is by_val:
            mark = "   <- CHON theo kiem dinh trong"
        elif a is by_test:
            mark = "   (test cao nhat -- KHONG dung de chon)"
        print(f"  {a['name']:22s} {a['val']:10.4f} {a['test']:8.2f}  {a['n']:3d}  {a['cfg']}{mark}")

    if by_val is None:
        print("\nno arm can be chosen by validation")
        return 1
    if by_test is not by_val:
        print(f"\nCANH BAO: arm co test cao nhat ({by_test['name']}, {by_test['test']:.2f}%) "
              f"khac arm chon theo kiem dinh ({by_val['name']}, {by_val['test']:.2f}%).")
        print("         Bao cao arm chon theo kiem dinh. Chon theo test la tinh chinh "
              "tren tap kiem tra.")

    base = arms[0]
    if not base["usable"]:
        print(f"\nbaseline {base['name']} unusable ({base['why']}); no paired comparison")
        return 0
    if by_val is base:
        print(f"\nvalidation chooses the baseline itself: no variant beats {base['name']}")
        return 0
    common = sorted(set(base["per"]) & set(by_val["per"]))
    t = paired_test([by_val["per"][s] for s in common], [base["per"][s] for s in common])
    up = sum(by_val["per"][s] > base["per"][s] for s in common)
    print(f"\n{by_val['name']}  -  {base['name']}   (paired over {len(common)} subjects)")
    print(f"  {t['mean_diff']:+.2f} pp   CI [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]   "
          f"p={t['p']:.4f}   {up}/{len(common)} nguoi")
    print("  -> " + ("KHAC BIET" if t["ci_lo"] > 0 or t["ci_hi"] < 0
                     else "khong phan biet duoc voi nhieu"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
