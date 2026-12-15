"""Readers that turn result rows into the reported numbers.

Usage: python scripts/read.py <command> [args]

Commands:
  arm           Paired comparison of two arms over the same subjects.  No GPU.
  gap           The primary endpoint: S3' minus S4, paired over subjects.
  select        Choose among feature variants WITHOUT tuning on the test set.  No GPU.
  gap-metric    Stimulus gap and retention under a chosen metric, for both representations.
  clip-gain     Covariance minus DE with the film as the unit, in the matched cells.
  ablation      The ablation table: what inside the covariance representation carries the gain.
  a8            One dataset-property row (crop, montage, 20 subjects) against its reference.
  a9-norm       The matched cells with the normaliser fitted on training clips only.
  a10           Ablation rows in the matched cells, SEED-VII.
  a11           Smoothing context against window placement on the crop's grid.
  profile       How the three datasets differ, no training.
  pair          Per-subject S3p and S4 accuracy for a DE/covariance pair.
  collect       Gather the readings into one file per analysis.
"""
import argparse
import glob
import json
import numpy as np
import os
import scipy.io
import sys
from collections import Counter, defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
sys.path.insert(0, _HERE)

from seedvii.arms import arm_diff, arm_key, arm_label  # noqa: E402
from seedvii.config import HP_GRIDS, hp_grid, hp_key  # noqa: E402
from seedvii.datasets import get_spec  # noqa: E402
from seedvii.metrics import METRICS, metric_value  # noqa: E402
from seedvii.stats import bootstrap_ci, paired_test, rank_biserial  # noqa: E402
from seedvii.version import harness_version  # noqa: E402
from checks import WINDOW  # noqa: E402
from extract import band_covariances, subject_ids  # noqa: E402


# ==========================================================================
# arm
# ==========================================================================
ARM_DOC = """Paired comparison of two arms over the same subjects.  No GPU.

``read_repro.py`` prints two independent means and their unpaired sds, which
overstates the error bar whenever the arms share subjects, seed and splits --
which every arm in this project does.  A 1.44 pp difference sitting inside a
1.18 pp *unpaired* SEM may be well outside the paired one, because the
subject-to-subject variance (sd ~5.3) is common to both sides and cancels.

    python scripts/read.py arm results/norm_session results/xs_sem_paper --cell S3

Reports the paired mean difference, a bootstrap CI on it, a Wilcoxon signed-rank
test, and the rank-biserial effect size -- all from seedvii.stats, the same
machinery `read.py gap` uses for the S3'-S4 endpoint.
"""

def arm_load(results_dir, cell, metric, hp=None, with_configs=False, with_seeds=False,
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
    and the rest over one.  That happened once in a write-up.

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


def arm_main():
    ap = argparse.ArgumentParser(description=ARM_DOC,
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
    by_a, cfg_a = arm_load(args.baseline, args.cell, args.metric, with_configs=True, **kw)
    by_b, cfg_b = arm_load(args.arm, args.cell, args.metric, with_configs=True, **kw)
    _, sd_a = arm_load(args.baseline, args.cell, args.metric, with_seeds=True, **kw)
    _, sd_b = arm_load(args.arm, args.cell, args.metric, with_seeds=True, **kw)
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




def arm_cli():
    raise SystemExit(arm_main())


# ==========================================================================
# gap
# ==========================================================================
GAP_DOC = """The primary endpoint: S3' minus S4, paired over subjects.

S3' and S4 are matched in everything except whether the test clips were in
training -- same 73 training clips, same training subjects, same inner-validation
subjects (splits.py seeds the val split on (seed, test_subject) only).  So the
difference isolates stimulus overlap rather than training-set size or model
selection.

    python scripts/read.py gap results/xstim

Only rounds that are complete for BOTH cells across ALL subjects are used.
Mixing a finished round with a half-finished one would average different numbers
of rounds into different subjects, biasing both the means and the pairing -- and
a partial run is the normal state to read this in.
"""

CHANCE = 100.0 / 7.0
#: Baseline the retention ratio is measured above. Chance by default; the
#: majority-class rate is the other defensible choice and --floor takes it.
FLOOR = CHANCE


def set_chance(n_classes):
    """Chance, and the default retention floor, for an n-way task: 7 for
    SEED-VII and EmoEEG-MC, 9 for FACED."""
    global CHANCE, FLOOR
    CHANCE = 100.0 / n_classes
    FLOOR = CHANCE


def gap_load(results_dir):
    rows = []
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
                if "error" not in r:
                    rows.append(r)
    return rows


def complete_rounds(rows, cells=("S3p", "S4")):
    """Rounds where every cell has every subject."""
    seen = defaultdict(lambda: defaultdict(set))
    subjects = {r["test_subject"] for r in rows}
    for r in rows:
        if r["cell"] in cells:
            seen[r["round"]][r["cell"]].add(r["test_subject"])
    good = []
    for rd, per_cell in seen.items():
        if all(per_cell.get(c, set()) == subjects for c in cells):
            good.append(rd)
    return sorted(good), sorted(subjects)


def gap_per_subject(rows, cell, rounds, how, config=None):
    """Grid mean, or one configuration's mean, per subject.

    ``how="innerval"`` used to take, for each (subject, round), the row with the
    highest best_val. With one configuration on disk and three seeds that
    selects the SEED, not the configuration: it threw away two thirds of the
    data and picked on validation noise, and the test number went DOWN rather
    than up -- 57.69 to 56.69 on covg -- which is what selecting on noise looks
    like. It also disagreed with read.py select on the same quantity, and the
    disagreement read as a mixed estimator rather than as a bug here.

    Inner-validation selection means the same thing everywhere in this project:
    ONE configuration, chosen by its mean validation score, then seeds and
    rounds averaged within a subject. ``config`` carries that choice in, so both
    cells are read at the same one.
    """
    bag = defaultdict(list)
    for r in rows:
        if r["cell"] != cell or r["round"] not in rounds:
            continue
        if how != "grid" and config is not None and hp_of(r) != config:
            continue
        bag[r["test_subject"]].append(r["accuracy"])
    return {s: sum(v) / len(v) for s, v in bag.items()}


def hp_of(row):
    """The configuration key from a row's job id."""
    p = str(row.get("job_id", "")).split("|")
    return p[4] if len(p) > 4 else None


def best_config(rows, rounds, cells=("S3p", "S4")):
    """The configuration with the highest mean validation score, over the cells
    and rounds actually being read -- so the choice never sees a test number."""
    by_cfg = defaultdict(list)
    for r in rows:
        if r["cell"] not in cells or r["round"] not in rounds:
            continue
        v = r.get("best_val")
        if v is not None and v == v:
            by_cfg[hp_of(r)].append(float(v))
    if not by_cfg:
        return None
    return max(by_cfg, key=lambda c: sum(by_cfg[c]) / len(by_cfg[c]))


def retention(a_d, b_d, floor):
    """Per subject, the share of above-floor headroom that survives unseen stimuli.

        rho_s = (unseen_s - floor) / (seen_s - floor)

    The raw gap in points is the wrong instrument for comparing two
    representations. A representation that scores higher on seen stimuli has
    more to lose, so at EQUAL robustness it shows the larger drop -- which is
    how the gap alone makes the better representation look more stimulus-bound.
    Normalising by each subject's own headroom asks what FRACTION survives,
    and that is the quantity the comparison actually needs.

    Subjects at or below the floor on the seen cell are dropped rather than
    clamped. The ratio is meaningless when the denominator is zero or negative,
    and clamping would invent a number instead of refusing one; the count of
    dropped subjects is returned so it can be reported rather than hidden.
    """
    rho, dropped = {}, []
    for s in sorted(set(a_d) & set(b_d)):
        head = a_d[s] - floor
        # Accuracies come back from float32; one exactly at chance (1/9 on
        # FACED) lands ~1e-8 above the float64 floor. That is "at the floor".
        if head <= 1e-6:
            dropped.append(s)
            continue
        rho[s] = (b_d[s] - floor) / head
    return rho, dropped


def gap_main(results_dir):
    rows = gap_load(results_dir)
    if not rows:
        sys.exit(f"no usable rows in {results_dir}")

    rounds, subjects = complete_rounds(rows)
    if not rounds:
        have = defaultdict(set)
        for r in rows:
            have[r["cell"]].add(r["round"])
        sys.exit("no round is complete for both S3p and S4 across all subjects yet.\n"
                 f"  rounds seen per cell: {{{', '.join(f'{c}: {sorted(v)}' for c, v in have.items())}}}\n"
                 f"  subjects seen: {len(subjects)}")

    arms = sorted({arm_key(r) for r in rows})
    print(f"complete rounds: {rounds}   subjects: {len(subjects)}   "
          f"chance: {CHANCE:.2f} %   harness {harness_version()}")
    print("S3' = stimulus SEEN, S4 = stimulus UNSEEN, matched on train clips, "
          "train subjects and val subjects.")
    if len(arms) > 1:
        print()
        print("  " + "!" * 68)
        print(f"  !! This directory holds {len(arms)} configurations, reported "
              f"SEPARATELY below.")
        for k in arms:
            print(f"  !!   {arm_label(k):52} {sum(1 for r in rows if arm_key(r) == k):6d} rows")
        print("  !! A gap averaged across them belongs to no configuration.")
        print("  !! Quote only the arm you meant to run, and check its round count.")
        print("  " + "!" * 68)
    print()

    for key in arms:
        mrows = [r for r in rows if arm_key(r) == key]
        rounds, subjects = complete_rounds(mrows)
        print(f"===== {arm_label(key)} =====")
        if not rounds:
            print(f"  no round complete for both cells across all subjects "
                  f"({len(mrows)} rows) -- not readable\n")
            continue
        print(f"  complete rounds: {rounds}   subjects: {len(subjects)}")
        cfg = best_config(mrows, rounds)
        for how, label in (("grid", "grid mean"),
                           ("innerval", f"inner-val ({cfg})")):
            a_d = gap_per_subject(mrows, "S3p", rounds, how, cfg)
            b_d = gap_per_subject(mrows, "S4", rounds, how, cfg)
            common = sorted(set(a_d) & set(b_d))
            if len(common) < 6:
                print(f"  {label:20} only {len(common)} paired subjects -- too few")
                continue
            a = [a_d[s] for s in common]
            b = [b_d[s] for s in common]
            gap = [x - y for x, y in zip(a, b)]
            t = paired_test(a, b)
            lo, hi = bootstrap_ci(gap)
            rb = rank_biserial(a, b)
            print(f"  {label:20} S3'={100*sum(a)/len(a):6.2f} %   "
                  f"S4={100*sum(b)/len(b):6.2f} %   "
                  f"gap={100*sum(gap)/len(gap):+6.2f} pp")
            print(f"  {'':20} 95% CI [{100*lo:+.2f}, {100*hi:+.2f}] pp   "
                  f"p={t['p']:.4f}   rank-biserial={rb:+.3f}   n={len(common)}")
            rho, dropped = retention(a_d, b_d, FLOOR / 100.0)
            if len(rho) >= 6:
                vals = [rho[s] for s in sorted(rho)]
                rlo, rhi = bootstrap_ci(vals)
                note = (f"   ({len(dropped)} subject(s) dropped: at or below the "
                        f"floor when seen)" if dropped else "")
                print(f"  {'':20} retention rho={100*sum(vals)/len(vals):6.2f} %   "
                      f"95% CI [{100*rlo:.2f}, {100*rhi:.2f}]   "
                      f"floor={FLOOR:.2f} %{note}")
            else:
                print(f"  {'':20} retention rho: only {len(rho)} usable subjects "
                      f"-- not reported")
        print()

    print("gap > 0 and CI excluding 0: performance drops on unseen stimuli, so part")
    print("  of the cross-subject number was stimulus-specific rather than emotional.")
    print("gap ~ 0 with a tight CI: the representation is stimulus-independent -- a")
    print("  positive result we have not seen published, and the stronger claim.")


def compare(arm_dir, base_dir, how="grid"):
    """gap(arm) - gap(base), paired over subjects, on the rounds complete in BOTH.

    Negative means the arm's drop from seen to unseen stimuli is smaller -- its
    representation depends less on which video was playing.
    """
    ra, rb = gap_load(arm_dir), gap_load(base_dir)
    for name, rows in ((arm_dir, ra), (base_dir, rb)):
        keys = {arm_key(r) for r in rows}
        if len(keys) != 1:
            sys.exit(f"{name}: expected one configuration, found {len(keys)}; "
                     f"a gap averaged across configurations belongs to none of them")
    rounds = sorted(set(complete_rounds(ra)[0]) & set(complete_rounds(rb)[0]))
    if not rounds:
        sys.exit("no round is complete for both S3p and S4 in both directories")

    def cells(rows):
        cfg = best_config(rows, rounds)
        return (gap_per_subject(rows, "S3p", rounds, how, cfg),
                gap_per_subject(rows, "S4", rounds, how, cfg))

    def gaps(rows):
        a, b = cells(rows)
        return {s: a[s] - b[s] for s in set(a) & set(b)}

    ga, gb = gaps(ra), gaps(rb)
    common = sorted(set(ga) & set(gb))
    if len(common) < 6:
        sys.exit(f"only {len(common)} subjects in both directories -- too few")
    x, y = [ga[s] for s in common], [gb[s] for s in common]
    d = [p - q for p, q in zip(x, y)]
    t = paired_test(x, y)
    lo, hi = bootstrap_ci(d)
    mean = 100 * sum(d) / len(d)
    print(f"gap comparison ({how})   rounds {rounds}   subjects {len(common)}   "
          f"harness {harness_version()}")
    print(f"  gap(arm)  = {100 * sum(x) / len(x):+6.2f} pp   {arm_dir}")
    print(f"  gap(base) = {100 * sum(y) / len(y):+6.2f} pp   {base_dir}")
    print(f"  arm - base  {mean:+6.2f} pp   95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}]   "
          f"p={t['p']:.4f}")
    print("  -> the arm's gap is " + ("narrower" if mean < 0 else "wider")
          + (" (CI excludes 0)" if lo > 0 or hi < 0 else " (not distinguishable from 0)"))

    # The same comparison on the scale that can be compared. A raw gap punishes
    # the stronger representation for having more to lose; the retention ratio
    # does not, and on this data the two disagree in DIRECTION -- which is the
    # whole reason this block exists.
    rho_a, drop_a = retention(*cells(ra), FLOOR / 100.0)
    rho_b, drop_b = retention(*cells(rb), FLOOR / 100.0)
    shared = sorted(set(rho_a) & set(rho_b))
    out = {"diff": mean, "ci": (100 * lo, 100 * hi), "p": t["p"],
           "n": len(common), "rounds": rounds}
    if len(shared) < 6:
        print(f"  retention: only {len(shared)} subjects usable in both -- not reported")
        return out
    u = [rho_a[s] for s in shared]
    v = [rho_b[s] for s in shared]
    dr = [p - q for p, q in zip(u, v)]
    tr = paired_test(u, v)
    rlo, rhi = bootstrap_ci(dr)
    rmean = 100 * sum(dr) / len(dr)
    dropped = sorted(set(drop_a) | set(drop_b))
    print(f"  retention (floor {FLOOR:.2f} %, n={len(shared)}"
          + (f", {len(dropped)} dropped below floor" if dropped else "") + ")")
    print(f"    rho(arm)  = {100 * sum(u) / len(u):6.2f} %   {arm_dir}")
    print(f"    rho(base) = {100 * sum(v) / len(v):6.2f} %   {base_dir}")
    print(f"    arm - base  {rmean:+6.2f} pp   95% CI [{100 * rlo:+.2f}, {100 * rhi:+.2f}]   "
          f"p={tr['p']:.4f}")
    print("    -> the arm retains " + ("more" if rmean > 0 else "less")
          + (" (CI excludes 0)" if rlo > 0 or rhi < 0 else " (not distinguishable from 0)"))
    if (mean < 0) != (rmean > 0):
        print("    !! gap and retention DISAGREE in direction. The gap is the one that")
        print("    !! confounds robustness with headroom; report retention, and say so.")
    out["retention"] = {"arm": 100 * sum(u) / len(u), "base": 100 * sum(v) / len(v),
                        "diff": rmean, "ci": (100 * rlo, 100 * rhi), "p": tr["p"],
                        "n": len(shared), "floor": FLOOR}
    return out




def gap_cli():
    global FLOOR
    import argparse

    ap = argparse.ArgumentParser(description=GAP_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", nargs="?", default="results/xstim")
    ap.add_argument("--n-classes", type=int, default=7,
                    help="7 for SEED-VII and EmoEEG-MC, 9 for FACED; sets chance "
                         "and the default floor")
    ap.add_argument("--floor", type=float, default=None,
                    help="percentage the retention ratio is measured above. "
                         f"Default {CHANCE:.2f} (chance). Pass the majority-class "
                         "rate to check the conclusion is not an artefact of the "
                         "floor.")
    ap.add_argument("--against", default=None,
                    help="baseline directory: report gap(results_dir) - gap(against), "
                         "paired over subjects")
    a = ap.parse_args()
    set_chance(a.n_classes)
    FLOOR = a.floor if a.floor is not None else CHANCE
    if a.against:
        compare(a.results_dir, a.against)
    else:
        gap_main(a.results_dir)


# ==========================================================================
# select
# ==========================================================================
SEL_DOC = """Choose among feature variants WITHOUT tuning on the test set.  No GPU.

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

    python scripts/read.py select results/win800lds results/q3em4 results/mt5
"""

_sel_HERE = os.path.dirname(os.path.abspath(__file__))



def grid_configs(name):
    """The configuration keys of one hyper-parameter grid.

    A results directory can hold more than one grid: --hp-grid wide appends its
    18 configurations to the paper's 18 in the SAME directory, because the ids
    of positions 0-17 are unchanged.  A claim made on the paper's own grid then
    has to be read from those 18 alone, or the arm has searched a larger space
    than the baseline it is compared with.
    """
    return {hp_key(h) for h in hp_grid(name)}


def sel_load(d, cell):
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
        # observations, and the printed CI came out narrower than `read.py arm`'s on
        # the same comparison (+13.98 [+12.42, +15.52] against [+11.62,
        # +16.42]). No reported number came from this path, but it misled
        # a reading of the results.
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
        rows = sel_load(d, cell)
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


def sel_main(argv=None):
    ap = argparse.ArgumentParser(description=SEL_DOC,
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




def sel_cli():
    raise SystemExit(sel_main())


# ==========================================================================
# gap-metric
# ==========================================================================
GM_DOC = """Stimulus gap and retention under a chosen metric, for both representations.

Post hoc check. The stimulus gap is read on window accuracy (``read.py gap``). Test clips differ in length, so the two
matched cells weight the classes differently, and a model biased towards some
classes can show a gap that comes from that weighting alone (CLISA's negative
gap on SEED-VII). This reader repeats the gap and retention with each class
weighted equally (``--metric balanced``) and, as a check that nothing else
changed, with window accuracy, which must reproduce ``read.py gap``.

Same rules as ``read.py gap``: rounds complete for both cells in BOTH
directories, seeds and rounds averaged within a subject, paired over subjects,
retention floor at chance.

    python scripts/read.py gap-metric DE_DIR COV_DIR --n-classes 7 --metric balanced
"""

def cells(rows, rounds, metric):
    """Per subject mean of ``metric`` in S3p and in S4 over the given rounds."""
    out = {}
    for cell in ("S3p", "S4"):
        bag = {}
        for r in rows:
            if r["cell"] == cell and r["round"] in rounds:
                bag.setdefault(r["test_subject"], []).append(metric_value(r, metric))
        out[cell] = {s: float(np.mean(v)) for s, v in bag.items()}
    return out["S3p"], out["S4"]


def gm_paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    lo, hi = bootstrap_ci(d)
    return {"mean": 100 * float(np.mean(d)), "ci": (100 * lo, 100 * hi),
            "p": paired_test(x, y)["p"]}


def gm_read(de_dir, cov_dir, n_classes, metric):
    floor = 1.0 / n_classes
    rd, rc = gap_load(de_dir), gap_load(cov_dir)
    rounds = sorted(set(complete_rounds(rd)[0]) & set(complete_rounds(rc)[0]))
    res = {"metric": metric, "rounds": rounds}
    gaps, rhos = {}, {}
    for name, rows in (("de", rd), ("cov", rc)):
        seen, unseen = cells(rows, rounds, metric)
        subj = sorted(set(seen) & set(unseen))
        res[name] = {"seen": 100 * np.mean([seen[s] for s in subj]),
                     "unseen": 100 * np.mean([unseen[s] for s in subj]),
                     "gap": gm_paired([seen[s] for s in subj], [unseen[s] for s in subj]),
                     "n": len(subj)}
        gaps[name] = {s: seen[s] - unseen[s] for s in subj}
        rho, dropped = retention(seen, unseen, floor)
        rhos[name] = rho
        res[name]["retention"] = 100 * float(np.mean(list(rho.values()))) if rho else None
        res[name]["dropped"] = len(dropped)
    common = sorted(set(gaps["de"]) & set(gaps["cov"]))
    res["gap_cov_minus_de"] = gm_paired([gaps["cov"][s] for s in common],
                                     [gaps["de"][s] for s in common])
    shared = sorted(set(rhos["de"]) & set(rhos["cov"]))
    if len(shared) >= 6:
        res["retention_cov_minus_de"] = gm_paired([rhos["cov"][s] for s in shared],
                                               [rhos["de"][s] for s in shared])
        res["retention_n"] = len(shared)
    return res


def gm_main(argv=None):
    ap = argparse.ArgumentParser(description=GM_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("de_dir")
    ap.add_argument("cov_dir")
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--metric", default="balanced", choices=["accuracy", "balanced"])
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    res = gm_read(a.de_dir, a.cov_dir, a.n_classes, a.metric)
    for name in ("de", "cov"):
        r = res[name]
        g = r["gap"]
        print(f"{name:4s} seen {r['seen']:6.2f}  unseen {r['unseen']:6.2f}  gap {g['mean']:+6.2f} "
              f"[{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] p={g['p']:.4f}  "
              f"retention {r['retention']:.2f} % (n={r['n']}, {r['dropped']} below floor)")
    g = res["gap_cov_minus_de"]
    print(f"gap cov - de  {g['mean']:+6.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] p={g['p']:.4f}")
    if "retention_cov_minus_de" in res:
        g = res["retention_cov_minus_de"]
        print(f"retention cov - de  {g['mean']:+6.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] "
              f"p={g['p']:.4f} (n={res['retention_n']})")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0




def gm_cli():
    raise SystemExit(gm_main())


# ==========================================================================
# clip-gain
# ==========================================================================
CG_DOC = """Covariance minus DE with the film as the unit, in the matched cells.

Post hoc: is the gain on withheld clips carried by a few films? Intervals over
subjects resample subjects only; every subject watched the same films, so a gain that came
from a handful of clips could still give a narrow interval over subjects.

In a matched-cell round each test clip is the only clip of its emotion, so row
c of the confusion matrix is that clip's windows. That recovers accuracy per
(subject, clip, seed) from rows already on disk. Rounds that test two clips of
one emotion cannot be split and are skipped (counted). Only rounds complete for
both cells in BOTH directories are used, as in `read.py gap`.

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

    python scripts/read.py clip-gain DE_DIR COV_DIR --dataset seedvii [--json OUT]
"""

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


def cg_read(de_dir, cov_dir, dataset):
    spec = get_spec(dataset)
    rd, rc = gap_load(de_dir), gap_load(cov_dir)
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


def cg_main(argv=None):
    ap = argparse.ArgumentParser(description=CG_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("de_dir")
    ap.add_argument("cov_dir")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--json", help="write the full result here")
    a = ap.parse_args(argv)
    res = cg_read(a.de_dir, a.cov_dir, a.dataset)
    show(res)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)




def cg_cli():
    cg_main()


# ==========================================================================
# ablation
# ==========================================================================
ABL_DOC = """The ablation table: what inside the covariance representation carries the gain.

Every arm here is the same model, the same configuration, the same three seeds,
the same windows and clips, and the same 9,765-number input shape.  Only the
CONTENT of those numbers changes, so each row is one sentence about the
representation and nothing else.

Two reference columns, because a row means different things against each:

  vs DE        is this component, alone, worth more than the released feature?
  vs full      how much of the full representation's gain does removing it cost?

Read in one pass so the table and the text cannot drift apart, and with the same
guards ``read.py arm`` carries: a directory whose subjects are averaged over
different seeds or different configurations is refused, not quietly averaged,
and so is a TABLE whose arms hold different numbers of draws -- base9 carries
six seeds from the distillation round while every covariance arm carries three,
which would put a quieter estimate in the reference column than in the rows
compared against it.  ``--seeds`` is the repair: read every arm over the draws
they all share.

    python scripts/read.py ablation --cell S3 --seeds 0,1,2

Rule, fixed before the runs (scripts/run_ablation.sh): these rows DESCRIBE the
representation, they do not select it.  The paper's number stays the full
representation's whatever a band row scores -- picking the best band after
seeing this table is choosing on the test set.
"""

_abl_HERE = os.path.dirname(os.path.abspath(__file__))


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


def abl_read(results_dir, cell, metric, root, method, allow_uneven, seeds=None):
    """``(subject_map, note, seed_set)`` for one arm, refusing an uneven one."""
    path = os.path.join(root, results_dir)
    if not os.path.isdir(path):
        return None, f"{results_dir}: no such directory", None
    by_method, cfg = arm_load(path, cell, metric, with_configs=True, seeds=seeds)
    _, sds = arm_load(path, cell, metric, with_seeds=True, seeds=seeds)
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


def abl_main(argv=None):
    ap = argparse.ArgumentParser(description=ABL_DOC,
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
        v, note, seeds = abl_read(d, args.cell, args.metric, args.root, args.method,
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




def abl_cli():
    raise SystemExit(abl_main())


# ==========================================================================
# a8
# ==========================================================================
A8_DOC = """read one row against its reference.

g = covariance - DE in the row, and dg = g(row) - g(reference), both paired over
the row's subjects; established when the bootstrap CI excludes 0 AND Wilcoxon
p < 0.05. Accuracy is window accuracy in cell S3, seeds averaged within a
subject, at one configuration (each directory must hold only that one, or
``--hp`` picks it from the reference's grid).

    python scripts/read.py a8 ROW_DE ROW_COV REF_DE REF_COV --hp 64,3e-05,0.0001         [--upper 4.22 | --lower 12.27]
"""

def a8_hp_key(row):
    h = row.get("hp") or {}
    return (int(h.get("embed_dim", 0)), float(h.get("lr", 0)), float(h.get("weight_decay", 0)))


def a8_per_subject(d, hp=None):
    """{subject: mean S3 accuracy over seeds} at ``hp`` (or the one config present)."""
    bag, keys = {}, set()
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or r.get("cell") != "S3":
                continue
            if hp is not None and a8_hp_key(r) != hp:
                continue
            keys.add(a8_hp_key(r))
            bag.setdefault(r["test_subject"], {}).setdefault(r["seed"], r["accuracy"])
    if len(keys) != 1:
        sys.exit(f"{d}: {len(keys)} configurations after filtering; expected one")
    seeds = {len(v) for v in bag.values()}
    return {s: float(np.mean(list(v.values()))) for s, v in bag.items()}, keys.pop(), seeds


def a8_paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    lo, hi = bootstrap_ci(d)
    p = paired_test(x, y)["p"]
    est = (lo > 0 or hi < 0) and p < 0.05
    return {"mean": 100 * float(np.mean(d)), "ci": [100 * lo, 100 * hi], "p": p,
            "established": bool(est), "better": int(sum(v > 0 for v in d))}


def a8_main(argv=None):
    ap = argparse.ArgumentParser(description=A8_DOC,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("row_de")
    ap.add_argument("row_cov")
    ap.add_argument("ref_de")
    ap.add_argument("ref_cov")
    ap.add_argument("--hp", required=True, help="embed_dim,lr,weight_decay")
    ap.add_argument("--upper", type=float, default=None,
                    help="SEED-VII rows: g(row) <= this brings it into range")
    ap.add_argument("--lower", type=float, default=None,
                    help="sub20 rows: g(row) >= this reaches SEED-VII's size")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    e, lr, wd = a.hp.split(",")
    hp = (int(e), float(lr), float(wd))
    rd, kd, sd = a8_per_subject(a.row_de, hp)
    rc, kc, sc = a8_per_subject(a.row_cov, hp)
    fd, _, _ = a8_per_subject(a.ref_de, hp)
    fc, _, _ = a8_per_subject(a.ref_cov, hp)
    subj = sorted(set(rd) & set(rc) & set(fd) & set(fc))
    g_row = [rc[s] - rd[s] for s in subj]
    g_ref = [fc[s] - fd[s] for s in subj]
    out = {
        "n": len(subj), "seeds_per_subject": sorted(sd | sc), "hp": list(hp),
        "row": {"de": 100 * np.mean([rd[s] for s in subj]),
                "cov": 100 * np.mean([rc[s] for s in subj]),
                "g": a8_paired([rc[s] for s in subj], [rd[s] for s in subj])},
        "ref": {"de": 100 * np.mean([fd[s] for s in subj]),
                "cov": 100 * np.mean([fc[s] for s in subj]),
                "g": a8_paired([fc[s] for s in subj], [fd[s] for s in subj])},
        "dg": a8_paired(g_row, g_ref),
    }
    g = out["row"]["g"]["mean"]
    if a.upper is not None:
        out["verdict"] = ("reduces the gain" if out["dg"]["established"] and out["dg"]["mean"] < 0
                          else "does not reduce the gain")
        if out["verdict"] == "reduces the gain" and g <= a.upper:
            out["verdict"] += "; brings SEED-VII into the range of the other datasets"
    if a.lower is not None:
        out["verdict"] = ("raises the gain" if out["dg"]["established"] and out["dg"]["mean"] > 0
                          else "does not raise the gain")
        if out["verdict"] == "raises the gain" and g >= a.lower:
            out["verdict"] += "; reaches SEED-VII's size"
    for k in ("row", "ref"):
        r = out[k]
        print(f"{k:4s} DE {r['de']:6.2f}  cov {r['cov']:6.2f}  g {r['g']['mean']:+6.2f} "
              f"[{r['g']['ci'][0]:+.2f}, {r['g']['ci'][1]:+.2f}] p={r['g']['p']:.4f} "
              f"{'*' if r['g']['established'] else ' '} ({r['g']['better']}/{out['n']})")
    d = out["dg"]
    print(f"dg   {d['mean']:+6.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] p={d['p']:.4f} "
          f"{'*' if d['established'] else ' '}   n={out['n']} seeds={out['seeds_per_subject']}")
    if "verdict" in out:
        print("verdict:", out["verdict"])
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0




def a8_cli():
    raise SystemExit(a8_main())


# ==========================================================================
# a9-norm
# ==========================================================================
A9_DOC = """Normaliser fitted on training clips only: per arm/cell/dataset DE, cov, Δ; and Δ(arm)-Δ(per_session) in S4.

Usage: read.py a9-norm DATASET TAG OUT.json ARM_DE ARM_COV REF_DE REF_COV
(ARM_* are the a9-norm outputs of reproduce.sh, REF_* the per_session pair)."""

def a9_hpk(r):
    h = r.get("hp") or {}
    return (int(h.get("embed_dim", 0)), float(h.get("lr", 0)), float(h.get("weight_decay", 0)))

def a9_rows(d):
    out = []
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        for line in open(f):
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if "error" in r: continue
            out.append(r)
    return out

def a9_per_subject(rs, cell, hp):
    bag = {}
    for r in rs:
        if r.get("cell") != cell or a9_hpk(r) != hp or r["seed"] not in (0, 1, 2): continue
        bag.setdefault(r["test_subject"], {})[(r["seed"], r.get("round"))] = r["accuracy"]
    return bag

def a9_paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    lo, hi = bootstrap_ci(d); p = paired_test(x, y)["p"]
    return {"mean": 100*float(np.mean(d)), "ci": [100*lo, 100*hi], "p": float(p),
            "est": bool((lo > 0 or hi < 0) and p < 0.05)}

def a9_fmt(g): return f"{g['mean']:+.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] p={g['p']:.4g}{'*' if g['est'] else ''}"

def a9_main(ds, arm_de, arm_cov, ref_de, ref_cov):
    A = {k: a9_rows(v) for k, v in dict(ad=arm_de, ac=arm_cov, rd=ref_de, rc=ref_cov).items()}
    hps = {a9_hpk(r) for r in A["ad"]}; assert len(hps) == 1, hps; hp = hps.pop()
    res = {"dataset": ds, "hp": hp}
    for cell in ("S3p", "S4"):
        b = {k: a9_per_subject(v, cell, hp) for k, v in A.items()}
        subs = sorted(set.intersection(*[set(x) for x in b.values()]))
        # keys (seed, round) common to all four for every subject
        m = {k: [] for k in b}
        nkeys = set()
        for s in subs:
            ks = set.intersection(*[set(b[k][s]) for k in b]); nkeys.add(len(ks))
            for k in b: m[k].append(float(np.mean([b[k][s][q] for q in ks])))
        ga = a9_paired(m["ac"], m["ad"]); gr = a9_paired(m["rc"], m["rd"])
        da = [c - d for c, d in zip(m["ac"], m["ad"])]; dr = [c - d for c, d in zip(m["rc"], m["rd"])]
        dg = a9_paired(da, dr)
        res[cell] = dict(n=len(subs), keys_per_subject=sorted(nkeys),
                         arm_de=100*np.mean(m["ad"]), arm_cov=100*np.mean(m["ac"]), arm_g=ga,
                         ref_de=100*np.mean(m["rd"]), ref_cov=100*np.mean(m["rc"]), ref_g=gr, dg=dg,
                         arm_de_minus_ref_de=a9_paired(m["ad"], m["rd"]), arm_cov_minus_ref_cov=a9_paired(m["ac"], m["rc"]))
        r = res[cell]
        print(f"{ds} {cell} n={r['n']} keys={r['keys_per_subject']}")
        print(f"  arm: DE {r['arm_de']:.2f} cov {r['arm_cov']:.2f} g {a9_fmt(ga)}")
        print(f"  ref: DE {r['ref_de']:.2f} cov {r['ref_cov']:.2f} g {a9_fmt(gr)}")
        print(f"  dg = g(arm)-g(ref): {a9_fmt(dg)}")
        print(f"  DE arm-ref {a9_fmt(r['arm_de_minus_ref_de'])} | cov arm-ref {a9_fmt(r['arm_cov_minus_ref_cov'])}")
    return res



def a9_cli():
    ds, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
    a = sys.argv[4:8]
    json.dump(a9_main(ds, *a), open(out, "w"), indent=1, default=float)


# ==========================================================================
# a10
# ==========================================================================
A10_DOC = """Ablation rows in the matched cells, SEED-VII.
Per row and cell: row - DE, row - full covariance; and the row's gap
(S3p - S4) against full's gap. Per-subject means over (seed, round) keys
common to all three directories, at the row's hp.

Usage: read.py a10 ROW_DIR OUT.json [DE_DIR FULL_DIR]
DE_DIR and FULL_DIR default to the seedvii-pair outputs of reproduce.sh."""

DE, FULL = "results/kdg_base", "results/covg"

def a10_hpk(r):
    h = r.get("hp") or {}
    return (int(h.get("embed_dim", 0)), float(h.get("lr", 0)), float(h.get("weight_decay", 0)))

def a10_rows(d):
    out = []
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        for line in open(f):
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if "error" not in r: out.append(r)
    return out

def bag(rs, cell, hp):
    b = {}
    for r in rs:
        if r.get("cell") == cell and a10_hpk(r) == hp and r["seed"] in (0, 1, 2):
            b.setdefault(r["test_subject"], {})[(r["seed"], r.get("round"))] = r["accuracy"]
    return b

def a10_paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    lo, hi = bootstrap_ci(list(d)); p = paired_test(list(x), list(y))["p"]
    return {"mean": 100*float(d.mean()), "ci": [100*lo, 100*hi], "p": float(p),
            "est": bool((lo > 0 or hi < 0) and p < 0.05)}

def a10_fmt(g): return f"{g['mean']:+.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] p={g['p']:.3g}{'*' if g['est'] else ''}"

def a10_main(row_dir, out, de=DE, full=FULL):
    R = {"row": a10_rows(row_dir), "de": a10_rows(de), "full": a10_rows(full)}
    hps = {a10_hpk(r) for r in R["row"]}; assert len(hps) == 1, hps; hp = hps.pop()
    m = {}
    for cell in ("S3p", "S4"):
        b = {k: bag(v, cell, hp) for k, v in R.items()}
        subs = sorted(set.intersection(*[set(x) for x in b.values()]))
        m[cell] = {k: [] for k in b}; nk = set()
        for s in subs:
            ks = set.intersection(*[set(b[k][s]) for k in b]); nk.add(len(ks))
            for k in b: m[cell][k].append(float(np.mean([b[k][s][q] for q in ks])))
        m[cell]["n"], m[cell]["keys"] = len(subs), sorted(nk)
    res = {"row_dir": row_dir, "hp": hp}
    for cell in ("S3p", "S4"):
        c = m[cell]
        res[cell] = dict(n=c["n"], keys_per_subject=c["keys"],
                         de=100*np.mean(c["de"]), full=100*np.mean(c["full"]), row=100*np.mean(c["row"]),
                         row_minus_de=a10_paired(c["row"], c["de"]), row_minus_full=a10_paired(c["row"], c["full"]),
                         full_minus_de=a10_paired(c["full"], c["de"]))
        r = res[cell]
        print(f"{cell} n={r['n']} keys={r['keys_per_subject']} DE {r['de']:.2f} full {r['full']:.2f} row {r['row']:.2f}")
        print(f"  row-DE   {a10_fmt(r['row_minus_de'])}\n  row-full {a10_fmt(r['row_minus_full'])}\n  full-DE  {a10_fmt(r['full_minus_de'])}")
    assert m["S3p"]["n"] == m["S4"]["n"]
    gr = np.subtract(m["S3p"]["row"], m["S4"]["row"]); gf = np.subtract(m["S3p"]["full"], m["S4"]["full"])
    res["gap_row"], res["gap_full"] = 100*float(gr.mean()), 100*float(gf.mean())
    res["gap_row_minus_full"] = a10_paired(list(gr), list(gf))
    print(f"gap S3p-S4: row {res['gap_row']:.2f} full {res['gap_full']:.2f}; row-full {a10_fmt(res['gap_row_minus_full'])}")
    json.dump(res, open(out, "w"), indent=1)



def a10_cli():
    a10_main(*sys.argv[1:5])


# ==========================================================================
# a11
# ==========================================================================
A11_DOC = """g = covariance - DE per subject in rows A-D,
then the fixed comparisons g_B - g_A, g_C - g_B, g_D - g_A, g_B - g_D.

Usage: read.py a11 OUT.json [A11_DIR]
Rows A (the 30 s crop) and C (whole-clip features, last7:last7) are read from
results/a8 and results/a9; B and D from A11_DIR (default results/a11/seedvii)."""

HP = (64, 3e-05, 1e-04)


def a11_per_subject(d):
    acc = {}
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or r.get("cell") != "S3" or r.get("seed") not in (0, 1, 2):
                continue
            h = r.get("hp") or {}
            if (int(h.get("embed_dim", 0)), float(h.get("lr", 0)),
                    float(h.get("weight_decay", 0))) != HP:
                continue
            acc.setdefault(r["test_subject"], []).append(r["accuracy"])
    return {s: 100 * float(np.mean(v)) for s, v in acc.items()}, \
        {s: len(v) for s, v in acc.items()}


def a11_paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d)
    p = paired_test(a, b)["p"]
    return {"mean": float(np.mean(d)), "ci": [float(lo), float(hi)], "p": float(p),
            "est": bool((lo > 0 or hi < 0) and p < 0.05)}


def a11_main(out, a11="results/a11/seedvii"):
    rows = {
        "A": ("results/a8/seedvii/de_de800l30lds", "results/a8/seedvii/cov_cov800l30lds"),
        "B": (f"{a11}/de_B", f"{a11}/cov_B"),
        "C": ("results/a9/seedvii/de_win_last7-last7", "results/a9/seedvii/cov_win_last7-last7"),
        "D": (f"{a11}/de_D", f"{a11}/cov_D"),
    }
    per, res = {}, {}
    for k, (de, cov) in rows.items():
        (pd, nd), (pc, nc) = a11_per_subject(de), a11_per_subject(cov)
        if not pd or not pc:
            print(f"{k}: no rows yet"); continue
        bad = {s for s in set(nd) | set(nc) if nd.get(s) != 3 or nc.get(s) != 3}
        S = sorted(set(pd) & set(pc))
        per[k] = {s: pc[s] - pd[s] for s in S}
        res[k] = {"n": len(S), "incomplete_subjects": sorted(bad),
                  "de": float(np.mean([pd[s] for s in S])),
                  "cov": float(np.mean([pc[s] for s in S])),
                  "g": a11_paired([pc[s] for s in S], [pd[s] for s in S])}
        g = res[k]["g"]
        print(f"{k}: n={len(S)} DE {res[k]['de']:.2f} cov {res[k]['cov']:.2f} "
              f"g {g['mean']:+.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}]"
              f"{' incomplete ' + str(sorted(bad)) if bad else ''}")
    for x, y in (("B", "A"), ("C", "B"), ("D", "A"), ("B", "D")):
        if x in per and y in per:
            S = sorted(set(per[x]) & set(per[y]))
            c = a11_paired([per[x][s] for s in S], [per[y][s] for s in S])
            res[f"g{x}-g{y}"] = dict(c, n=len(S))
            print(f"g_{x} - g_{y}: {c['mean']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] "
                  f"p={c['p']:.3g}{'*' if c['est'] else ''}")
    json.dump(res, open(out, "w"), indent=1)




def a11_cli():
    a11_main(*sys.argv[1:3])


# ==========================================================================
# profile
# ==========================================================================
PROF_DOC = """How the three datasets differ, no training.

Per dataset it reports the counts the design fixes (subjects, channels, clips,
windows per clip and per subject) and, per band, the effective rank of the
spatial covariance: for each subject the band matrices of all 4 s windows are
averaged WITHOUT shrinkage, and the effective rank is exp of the entropy of the
normalised eigenvalues (Roy and Vetterli's definition). Divided by the channel
count it reads 1 when every direction carries equal power and falls when
preprocessing (independent component removal, common average reference)
leaves fewer independent directions. Reported, never tested.

Usage: python scripts/read.py profile --data-dir DIR --name NAME --out FILE
"""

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


def prof_main(argv=None):
    ap = argparse.ArgumentParser(description=PROF_DOC,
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




def prof_cli():
    raise SystemExit(prof_main())


# ==========================================================================
# pair
# ==========================================================================
PAIR_DOC = """Per-subject S3p and S4 accuracy for a DE/covariance pair, as JSON.

Usage: read.py pair DE_DIR COV_DIR [OUT.json]
Writes to OUT.json, or to stdout when it is omitted."""


def pair(de_dir, cov_dir):
    out = {}
    for rep, d in (("de", de_dir), ("cov", cov_dir)):
        for cell in ("S3p", "S4"):
            by, sds = arm_load(d, cell, "accuracy", with_seeds=True)
            name, vals = pick_method(by, None)
            out[f"{rep}_{cell}"] = {str(k): float(v) for k, v in vals.items()}
            out[f"{rep}_{cell}_seeds"] = sorted(str(x) for x in modal_seeds(sds[name]))
    return out


def pair_cli():
    if len(sys.argv) not in (3, 4):
        print(PAIR_DOC)
        return 2
    out = pair(sys.argv[1], sys.argv[2])
    if len(sys.argv) == 4:
        with open(sys.argv[3], "w") as fh:
            json.dump(out, fh)
    else:
        print(json.dumps(out))
    return 0


# ==========================================================================
# collect
# ==========================================================================
COLLECT_DOC = """Gather the readings written by the other commands into one file per analysis.

Usage: read.py collect IN_DIR OUT_DIR
IN_DIR holds the per-reading JSON files named as in scripts/reproduce.sh;
OUT_DIR receives stimulus_gap.json, film_gain.json, normaliser.json,
ablation.json, dataset_differences.json and dataset_profile.json."""

DATASETS3 = ("seedvii", "faced", "emoeegmc")

#: output file -> {key path: input file stem}
COLLECT_LAYOUT = {
    "stimulus_gap": {
        **{(d, "per_subject"): f"gap_{d}" for d in DATASETS3},
        **{(d, "window_weighted"): f"gapmetric_{d}_accuracy" for d in DATASETS3},
        **{(d, "emotion_weighted"): f"gapmetric_{d}_balanced" for d in DATASETS3},
    },
    "film_gain": {
        **{(d, "all_clips_normaliser"): f"clipgain_{d}" for d in DATASETS3},
        **{(d, "training_clips_normaliser"): f"a9_n1_clipgain_{d}" for d in DATASETS3},
    },
    "normaliser": {
        **{(d, "training_clips"): f"a9_n1_{d}" for d in DATASETS3},
        ("seedvii", "training_subjects_only"): "a9_n2_seedvii",
    },
    "ablation": {
        **{("correlation_loso", d): f"a9_corr_{d}" for d in DATASETS3},
        ("matched_cells_seedvii", "no_log"): "a10_nolog",
        ("matched_cells_seedvii", "off_diagonal"): "a10_offdiag",
        ("matched_cells_seedvii", "correlation"): "a10_corr",
    },
    "dataset_differences": {
        ("seedvii", "last_30s"): "a8_seedvii_l30",
        ("seedvii", "faced_30_electrodes"): "a8_seedvii_ch30",
        ("seedvii", "both"): "a8_seedvii_ch30l30",
        ("seedvii", "whole_clip_score_last7"): "a9_win_r1_r0",
        ("seedvii", "whole_clip_train_last7"): "a9_win_r2_r0",
        ("seedvii", "whole_clip_train_spread7"): "a9_win_r3_r0",
        ("seedvii", "crop_grid"): "a11_B_vs_ref",
        ("seedvii", "crop_grid_statistics_on_7"): "a11_D_vs_ref",
        ("seedvii", "smoothing_vs_placement"): "a11",
        ("faced", "20_subjects"): "a8_sub20_faced",
        ("emoeegmc", "20_subjects"): "a8_sub20_emoeegmc",
    },
    "dataset_profile": {(d,): f"profile_{d}" for d in DATASETS3},
}


def collect(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, layout in COLLECT_LAYOUT.items():
        out = {}
        for path, stem in layout.items():
            with open(os.path.join(in_dir, stem + ".json")) as fh:
                value = json.load(fh)
            node = out
            for k in path[:-1]:
                node = node.setdefault(k, {})
            node[path[-1]] = value
        with open(os.path.join(out_dir, name + ".json"), "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"{name}.json: {len(layout)} readings")


def collect_cli():
    if len(sys.argv) != 3:
        print(COLLECT_DOC)
        return 2
    collect(sys.argv[1], sys.argv[2])
    return 0


COMMANDS = {
    "arm": arm_cli,
    "gap": gap_cli,
    "select": sel_cli,
    "gap-metric": gm_cli,
    "clip-gain": cg_cli,
    "ablation": abl_cli,
    "a8": a8_cli,
    "a9-norm": a9_cli,
    "a10": a10_cli,
    "a11": a11_cli,
    "profile": prof_cli,
    "pair": pair_cli,
    "collect": collect_cli,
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
