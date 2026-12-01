"""The ablation table: what inside the covariance representation carries the gain.

Every arm here is the same model, the same configuration, the same three seeds,
the same windows and clips, and the same 9,765-number input shape.  Only the
CONTENT of those numbers changes, so each row is one sentence about the
representation and nothing else.

Two reference columns, because a row means different things against each:

  vs DE        is this component, alone, worth more than the released feature?
  vs full      how much of the full representation's gain does removing it cost?

Read in one pass so the table and the text cannot drift apart, and with the same
guards ``read_arm.py`` carries: a directory whose subjects are averaged over
different seeds or different configurations is refused, not quietly averaged,
and so is a TABLE whose arms hold different numbers of draws -- base9 carries
six seeds from the distillation round while every covariance arm carries three,
which would put a quieter estimate in the reference column than in the rows
compared against it.  ``--seeds`` is the repair: read every arm over the draws
they all share.

    python scripts/read_ablation.py --cell S3 --seeds 0,1,2

Rule, fixed before the runs (scripts/run_ablation.sh): these rows DESCRIBE the
representation, they do not select it.  The paper's number stays the full
representation's whatever a band row scores -- picking the best band after
seeing this table is choosing on the test set.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from read_arm import (coverage_problem, load, modal_seeds, pick_method,  # noqa: E402
                      seed_problem)
from seedvii.stats import paired_test  # noqa: E402

#: (label, results dir).  Order is the order the paper's table prints.
ARMS = [
    ("DE, full 4 s window",        "results/base9"),
    ("covariance, full",           "results/cov9"),
    ("relations only, no diag",    "results/cov9offdiag"),
    ("no tangent-space map",       "results/cov9nolog"),
    ("delta band only",            "results/cov9b1"),
    ("theta band only",            "results/cov9b2"),
    ("alpha band only",            "results/cov9b3"),
    ("beta band only",             "results/cov9b4"),
    ("gamma band only",            "results/cov9b5"),
    ("width control, shuffled",    "results/cov9shuf"),
]

#: The two columns every row is read against.
REF_DE, REF_FULL = "results/base9", "results/cov9"


def read(results_dir, cell, metric, root, method, allow_uneven, seeds=None):
    """``(subject_map, note, seed_set)`` for one arm, refusing an uneven one."""
    path = os.path.join(root, results_dir)
    if not os.path.isdir(path):
        return None, f"{results_dir}: no such directory", None
    by_method, cfg = load(path, cell, metric, with_configs=True, seeds=seeds)
    _, sds = load(path, cell, metric, with_seeds=True, seeds=seeds)
    name, vals = pick_method(by_method, method)
    if vals is None:
        return None, (f"{results_dir}: holds {len(by_method)} methods; "
                      f"pass --method"), None
    for kind, problem in (("configurations", coverage_problem(cfg[name])),
                          ("seeds", seed_problem(sds[name]))):
        if problem and not allow_uneven:
            return None, f"{results_dir}: UNEVEN {kind.upper()} -- {problem}", None
    drawn = frozenset(str(s) for s in modal_seeds(sds[name]))
    return vals, f"{len(vals)} subjects, seeds {','.join(sorted(drawn))}", drawn


def diff(base, arm):
    """Paired difference of two subject maps over the subjects they share."""
    common = sorted(set(base) & set(arm))
    if not common:
        return None
    xa, xb = [base[s] for s in common], [arm[s] for s in common]
    t = paired_test(xb, xa)
    return {"n": len(common), "diff": t["mean_diff"], "lo": t["ci_lo"],
            "hi": t["ci_hi"], "p": t["p"],
            "up": sum(1 for i, j in zip(xb, xa) if i > j)}


def cell_text(d):
    """One comparison, or the dashes that mean 'this row IS the reference'."""
    if d is None:
        return f"{'--':>29}"
    star = " " if d["lo"] <= 0 <= d["hi"] else "*"
    return f"{d['diff']:+6.2f} [{d['lo']:+6.2f},{d['hi']:+6.2f}]{star} {d['up']:2d}/{d['n']:2d}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="where results/ lives")
    ap.add_argument("--cell", default="S3")
    ap.add_argument("--metric", default="accuracy")
    ap.add_argument("--method", default=None)
    ap.add_argument("--seeds", default=None,
                    help="restrict EVERY arm to these seeds, e.g. 0,1,2. Needed "
                         "whenever the arms hold different numbers of draws: a "
                         "six-seed reference against three-seed rows is a "
                         "quieter estimate compared with noisier ones.")
    ap.add_argument("--allow-uneven", action="store_true",
                    help="read even when an arm's subjects are averaged over "
                         "different seeds or configurations. The row then mixes "
                         "the arm with whatever else is in the directory.")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    want = ({x.strip() for x in args.seeds.split(",") if x.strip()}
            if args.seeds else None)
    vals, notes, drawn, refused = {}, {}, {}, []
    for _, d in ARMS:
        v, note, seeds = read(d, args.cell, args.metric, args.root, args.method,
                              args.allow_uneven, seeds=want)
        notes[d] = note
        if v is None:
            refused.append(note)
        else:
            vals[d] = v
            drawn[d] = seeds

    for r in refused:
        print(f"  !! {r}")
    if len(set(drawn.values())) > 1 and not args.allow_uneven:
        shared = sorted(set.intersection(*[set(x) for x in drawn.values()]))
        print("  " + "!" * 66)
        print("  !! UNEVEN SEEDS ACROSS THE TABLE -- the arms hold different draws,")
        print("  !! so the reference column is not measured like the rows against it:")
        for d, ss in sorted(drawn.items()):
            print(f"  !!   {d:24} seeds {','.join(sorted(ss))}")
        if shared:
            print(f"  !! Read them over the draws they all share: --seeds {','.join(shared)}")
        else:
            print("  !! The arms share no seed; no like-for-like table exists.")
        print("  !! Or --allow-uneven to read anyway, and say so wherever it is quoted.")
        print("  " + "!" * 66)
        return 1
    if REF_DE not in vals or REF_FULL not in vals:
        print("  !! both reference arms are needed: "
              f"{REF_DE} and {REF_FULL}")
        return 1

    seen = sorted(set().union(*[set(x) for x in drawn.values()]))
    print(f"\n  cell {args.cell}, metric {args.metric}, "
          f"seeds {','.join(seen)}\n")
    print(f"  {'representation':26} {'acc':>6}   "
          f"{'vs DE':^29} {'vs full covariance':^29}")
    rows = []
    for label, d in ARMS:
        if d not in vals:
            continue
        v = vals[d]
        mean = sum(v.values()) / len(v)
        a = None if d == REF_DE else diff(vals[REF_DE], v)
        b = None if d == REF_FULL else diff(vals[REF_FULL], v)
        print(f"  {label:26} {mean:6.2f}   {cell_text(a)} {cell_text(b)}")
        rows.append({"label": label, "dir": d, "acc": mean,
                     "note": notes[d], "vs_de": a, "vs_full": b})
    print("\n  * the interval excludes zero.  Every difference is paired over "
          "the\n    subjects both arms share; the two columns share a "
          "reference, so\n    they are not independent of each other.\n")
    for r in rows:
        print(f"  {r['label']:26} {r['note']}")
    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
