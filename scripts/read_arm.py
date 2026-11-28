"""Paired comparison of two arms over the same subjects.  No GPU.

``read_repro.py`` prints two independent means and their unpaired sds, which
overstates the error bar whenever the arms share subjects, seed and splits --
which every arm in this project does.  A 1.44 pp difference sitting inside a
1.18 pp *unpaired* SEM may be well outside the paired one, because the
subject-to-subject variance (sd ~5.3) is common to both sides and cancels.

    python scripts/read_arm.py results/norm_session results/xs_sem_paper --cell S3

Reports the paired mean difference, a bootstrap CI on it, a Wilcoxon signed-rank
test, and the rank-biserial effect size -- all from seedvii.stats, the same
machinery read_gap.py uses for the S3'-S4 endpoint.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from seedvii.stats import bootstrap_ci, paired_test, rank_biserial  # noqa: E402
from seedvii.arms import arm_diff, arm_key, arm_label  # noqa: E402
from seedvii.metrics import METRICS, metric_value  # noqa: E402
from seedvii.version import harness_version  # noqa: E402


def load(results_dir, cell, metric, hp=None, with_configs=False, with_seeds=False,
         seeds=None):
    """Return ``{method: {subject: mean over that method's rows}}``.

    Grouping by method matters: a results directory can hold more than one --
    ``--methods vaswani,vaswani_at`` writes both into the same directory -- and
    averaging across them reports a number that is neither. That happened:
    results/vaswani gave 29.72 against read_repro.py's 29.95, because 29.72 is
    the mean of vaswani (29.95) and vaswani_at (29.49).

    ``hp`` keeps only one configuration.  ``with_configs`` also returns, per
    method and subject, the SET of configurations its mean was taken over --
    because arm_key deliberately leaves the configuration out, a directory that
    mixes a full sweep with a one-configuration screen averages some subjects
    over 18 configurations and others over one, and nothing downstream could
    see it.

    ``with_seeds`` returns the same for SEEDS, and for the same reason one step
    further along: a run still writing its later seeds gives every subject rows,
    so no count looks short, while some subjects are averaged over three seeds
    and the rest over one.  That reached a paper draft once.

    ``seeds`` keeps only those draws, which is how an arm carrying six seeds is
    compared with one carrying three: restrict both to the three they share.
    The alternative -- reading each over whatever it happens to hold -- puts a
    quieter estimate on one side of a paired difference and a noisier one on the
    other, and the guard below can then only refuse the comparison, never repair
    it.
    """
    bag = defaultdict(lambda: defaultdict(list))
    cfg = defaultdict(lambda: defaultdict(set))
    sds = defaultdict(lambda: defaultdict(set))
    for path in sorted(glob.glob(os.path.join(results_dir, "*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in r or r.get("cell") != cell:
                    continue
                parts = str(r.get("job_id", "")).split("|")
                hp_key = parts[4] if len(parts) > 4 else None
                if hp is not None and hp_key != hp:
                    continue
                seed = r.get("seed", parts[1] if len(parts) > 1 else None)
                if seeds is not None and str(seed) not in seeds:
                    continue
                # NOT r.get(metric): 'balanced' is derived from per_class_acc,
                # not stored.  Reading it directly found nothing and the caller
                # was told the directory held no rows.
                v = metric_value(r, metric)
                if v is None:
                    continue
                k = arm_key(r)
                bag[k][r["test_subject"]].append(100.0 * float(v))
                cfg[k][r["test_subject"]].add(hp_key)
                sds[k][r["test_subject"]].add(seed)
    vals = {m: {s: sum(v) / len(v) for s, v in subs.items()}
            for m, subs in bag.items()}
    if with_seeds:
        return vals, {m: {s: frozenset(c) for s, c in subs.items()}
                      for m, subs in sds.items()}
    if with_configs:
        return vals, {m: {s: frozenset(c) for s, c in subs.items()}
                      for m, subs in cfg.items()}
    return vals


def modal_configs(cfg_by_subject):
    """The configuration set most subjects were averaged over."""
    return Counter(cfg_by_subject.values()).most_common(1)[0][0]


def coverage_problem(cfg_by_subject):
    """``None`` when every subject's mean covers the same configurations,
    otherwise a sentence saying how many do not."""
    sets = Counter(cfg_by_subject.values())
    if len(sets) <= 1:
        return None
    modal, n_modal = sets.most_common(1)[0]
    odd = sum(1 for c in cfg_by_subject.values() if c != modal)
    return (f"{odd} of {len(cfg_by_subject)} subjects are averaged over a different "
            f"set of configurations than the other {n_modal} ({len(modal)} configs)")


def modal_seeds(seed_by_subject):
    """The seed set most subjects were averaged over."""
    return Counter(seed_by_subject.values()).most_common(1)[0][0]


def seed_problem(seed_by_subject):
    """``None`` when every subject's mean covers the same seeds, otherwise a
    sentence saying how many do not -- the signature of a run still writing."""
    sets = Counter(seed_by_subject.values())
    if len(sets) <= 1:
        return None
    modal, n_modal = sets.most_common(1)[0]
    odd = sum(1 for c in seed_by_subject.values() if c != modal)
    return (f"{odd} of {len(seed_by_subject)} subjects are averaged over a different "
            f"set of seeds than the other {n_modal} ({len(modal)} seeds) -- "
            f"is the run still writing?")


def pick_method(by_method, want):
    """``(method_name, subject_map)``, or ``(None, None)`` when ambiguous.

    ``--method`` is honoured whenever the directory holds it. When it does not,
    a directory holding exactly one method still resolves -- a cross-method
    comparison (``results/maet`` vs ``results/vaswani``) can only name one side
    -- but the resolved name is printed on every run, so the substitution is
    never silent. It used to be: ``--method maet_at`` against two directories
    holding only ``maet`` compared maet to maet and said nothing about it.
    """
    hits = [k for k in by_method if k and k[0] == want] if want is not None else []
    if len(hits) == 1:
        return hits[0], by_method[hits[0]]
    if len(by_method) == 1:
        k, mapping = next(iter(by_method.items()))
        return k, mapping
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline")
    ap.add_argument("arm")
    ap.add_argument("--cell", default="S3")
    ap.add_argument("--metric", default="accuracy", choices=METRICS)
    ap.add_argument("--method", default=None,
                    help="restrict to one method. Required when a results "
                         "directory holds more than one -- averaging across "
                         "methods reports a number that is neither of them.")
    ap.add_argument("--min-subjects", type=int, default=20)
    ap.add_argument("--hp", default=None,
                    help="restrict BOTH arms to one configuration, e.g. "
                         "d64_lr0.0003_wd0.01. Needed when a directory mixes a "
                         "full sweep with a one-configuration screen.")
    ap.add_argument("--seeds", default=None,
                    help="restrict BOTH arms to these seeds, e.g. 0,1,2. The "
                         "repair for UNEVEN SEEDS when one arm simply holds "
                         "more draws than the other: read both over the draws "
                         "they share instead of refusing the comparison.")
    ap.add_argument("--allow-uneven", action="store_true",
                    help="read even when subjects or arms are averaged over "
                         "different configuration sets. The difference then "
                         "mixes the arm with the grid.")
    args = ap.parse_args()
    seeds = ({s.strip() for s in args.seeds.split(",") if s.strip()}
             if args.seeds else None)

    name_a = os.path.basename(args.baseline.rstrip("/"))
    name_b = os.path.basename(args.arm.rstrip("/"))
    kw = dict(hp=args.hp, seeds=seeds)
    by_a, cfg_a = load(args.baseline, args.cell, args.metric, with_configs=True, **kw)
    by_b, cfg_b = load(args.arm, args.cell, args.metric, with_configs=True, **kw)
    _, sd_a = load(args.baseline, args.cell, args.metric, with_seeds=True, **kw)
    _, sd_b = load(args.arm, args.cell, args.metric, with_seeds=True, **kw)
    meth_a, a = pick_method(by_a, args.method)
    meth_b, b = pick_method(by_b, args.method)

    if a is None or b is None:
        print("  " + "!" * 66)
        for nm, by, got in ((name_a, by_a, a), (name_b, by_b, b)):
            if got is not None:
                continue
            if not by:
                print(f"  !! {nm} holds no rows for this cell/metric"
                      + (f" and --hp {args.hp}" if args.hp else ""))
                continue
            print(f"  !! {nm} holds {len(by)} configurations:")
            for k in sorted(by, key=lambda x: tuple(str(i) for i in x)):
                print(f"  !!   {arm_label(k):48} {len(by[k]):3d} subjects")
        print("  !! Averaging across configurations reports a number that is none of them.")
        print(f"  !! Pass --method with one of the names above"
              + (f" (not '{args.method}')." if args.method is not None else "."))
        print("  " + "!" * 66)
        return 1

    ca, cb = cfg_a[meth_a], cfg_b[meth_b]
    problems = [f"{nm}: {p}" for nm, p in ((name_a, coverage_problem(ca)),
                                           (name_b, coverage_problem(cb))) if p]
    if not problems and modal_configs(ca) != modal_configs(cb):
        sa, sb = modal_configs(ca), modal_configs(cb)
        problems.append(f"{name_a} averages over {len(sa)} configurations and "
                        f"{name_b} over {len(sb)} -- a grid mean against a "
                        f"different grid, not one arm against another")
    if problems and not args.allow_uneven:
        both = sorted(c for c in modal_configs(ca) & modal_configs(cb) if c)
        print("  " + "!" * 66)
        print("  !! UNEVEN CONFIGURATIONS -- the per-subject means are not comparable:")
        for p in problems:
            print(f"  !!   {p}")
        if both:
            print(f"  !! Pass --hp with a configuration both arms cover, e.g. --hp {both[0]}")
            if len(both) > 1:
                print(f"  !!   ({len(both)} shared: {', '.join(both[:4])}"
                      + (", ..." if len(both) > 4 else "") + ")")
        else:
            print("  !! The arms share no configuration; no fair single-config read exists.")
        print("  !! Or --allow-uneven to read anyway, and say so wherever it is quoted.")
        print("  " + "!" * 66)
        return 1

    sa_, sb_ = sd_a[meth_a], sd_b[meth_b]
    seed_issues = [f"{nm}: {p}" for nm, p in ((name_a, seed_problem(sa_)),
                                              (name_b, seed_problem(sb_))) if p]
    if not seed_issues and modal_seeds(sa_) != modal_seeds(sb_):
        seed_issues.append(f"{name_a} averages over {len(modal_seeds(sa_))} seeds "
                           f"and {name_b} over {len(modal_seeds(sb_))}")
    if seed_issues and not args.allow_uneven:
        print("  " + "!" * 66)
        print("  !! UNEVEN SEEDS -- one arm is averaged over more runs than the other,")
        print("  !! or over more runs for some subjects than for others:")
        for p in seed_issues:
            print(f"  !!   {p}")
        print("  !! A run still writing its later seeds looks complete here: every")
        print("  !! subject has rows. Wait for it, or --allow-uneven and say so.")
        shared = sorted(str(x) for x in modal_seeds(sa_) & modal_seeds(sb_))
        if shared:
            print(f"  !! If one arm simply holds more draws, read both over the "
                  f"shared\n  !! ones instead: --seeds {','.join(shared)}")
        print("  " + "!" * 66)
        return 1

    common = sorted(set(a) & set(b))

    print(f"cell {args.cell}   metric {args.metric}   harness {harness_version()}"
          + (f"   config {args.hp}" if args.hp else "")
          + f"   seeds {','.join(sorted(str(x) for x in modal_seeds(sa_)))}")
    print(f"  {name_a:18} {arm_label(meth_a):40} {len(a)} subjects")
    print(f"  {name_b:18} {arm_label(meth_b):40} {len(b)} subjects")
    print(f"  paired on {len(common)} common subjects")
    for nm, got in ((name_a, meth_a), (name_b, meth_b)):
        if args.method is not None and not str(arm_label(got)).startswith(args.method):
            print(f"  NOTE: {nm} holds no '{args.method}'; read '{got}', "
                  f"the only configuration it has.")

    if len(common) < args.min_subjects:
        print("  " + "!" * 66)
        print(f"  !! INCOMPLETE -- {len(common)}/{args.min_subjects} paired subjects.")
        print("  !! Unreadable. Wait, or pass --min-subjects for a smaller arm.")
        print("  " + "!" * 66)
        return 1

    xa = [a[s] for s in common]
    xb = [b[s] for s in common]
    d = [y - x for x, y in zip(xa, xb)]
    mean_a, mean_b = sum(xa) / len(xa), sum(xb) / len(xb)
    mean_d = sum(d) / len(d)

    lo, hi = bootstrap_ci(d)
    t = paired_test(xb, xa)
    rb = rank_biserial(xb, xa)
    wins = sum(1 for v in d if v > 0)

    print()
    print(f"  {name_a:22} {mean_a:6.2f} %")
    print(f"  {name_b:22} {mean_b:6.2f} %")
    print(f"  paired difference      {mean_d:+6.2f} pp   95% CI [{lo:+.2f}, {hi:+.2f}]")
    print(f"  wilcoxon p             {t.get('p', float('nan')):.4f}")
    print(f"  rank-biserial          {rb:+.3f}")
    print(f"  subjects improved      {wins}/{len(common)}")
    print()
    pv = t.get("p", float("nan"))
    ci_signif = lo > 0 or hi < 0
    p_signif = pv == pv and pv < 0.05

    diffs = arm_diff(meth_a, meth_b)
    if len(diffs) > 1:
        print("  " + "!" * 66)
        print(f"  !! CONFOUNDED -- these arms differ in {len(diffs)} ways:")
        for d in diffs:
            print(f"  !!   {d}")
        print("  !! The difference above cannot be attributed to any one of them.")
        print("  !! Re-run one arm so exactly one thing changes, or state all")
        print("  !! of the above whenever this number is quoted.")
        print("  " + "!" * 66)
        return 1
    if not diffs:
        print("  NOTE: these arms have identical configurations; any difference")
        print("  is seed or run-to-run noise, not an effect.")

    if ci_signif and p_signif:
        print(f"  ESTABLISHED: bootstrap CI and Wilcoxon agree, and {wins}/{len(common)} "
              f"subjects moved. The arm {'helps' if lo > 0 else 'HURTS'}.")
    elif ci_signif != p_signif:
        # The bootstrap CI is sensitive to the mean of the differences; the
        # signed-rank test is sensitive to how many subjects moved and in which
        # direction.  They disagree when a few large differences carry a mean
        # that most subjects do not share -- which is exactly when a single
        # verdict would mislead.  Report the disagreement instead of picking the
        # convenient half.
        print(f"  MARGINAL: bootstrap CI ({lo:+.2f}, {hi:+.2f}) and Wilcoxon "
              f"(p={pv:.4f}) DISAGREE, and {wins}/{len(common)} subjects moved.")
        print("  Treat as suggestive, not established. A few subjects with large")
        print("  differences can clear the CI while most subjects barely move.")
    else:
        print("  NOT ESTABLISHED: not distinguishable from no effect at n="
              f"{len(common)} (CI [{lo:+.2f}, {hi:+.2f}], p={pv:.4f}). More seeds "
              "would narrow it; more subjects are not available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
