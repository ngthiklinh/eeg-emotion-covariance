"""The primary endpoint: S3' minus S4, paired over subjects.

S3' and S4 are matched in everything except whether the test clips were in
training -- same 73 training clips, same training subjects, same inner-validation
subjects (splits.py seeds the val split on (seed, test_subject) only).  So the
difference isolates stimulus overlap rather than training-set size or model
selection.

    python scripts/read_gap.py results/xstim

Only rounds that are complete for BOTH cells across ALL subjects are used.
Mixing a finished round with a half-finished one would average different numbers
of rounds into different subjects, biasing both the means and the pairing -- and
a partial run is the normal state to read this in.
"""
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii.stats import bootstrap_ci, paired_test, rank_biserial
from seedvii.arms import arm_key, arm_label
from seedvii.version import harness_version  # noqa: E402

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


def load(results_dir):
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


def per_subject(rows, cell, rounds, how, config=None):
    """Grid mean, or one configuration's mean, per subject.

    ``how="innerval"`` used to take, for each (subject, round), the row with the
    highest best_val. With one configuration on disk and three seeds that
    selects the SEED, not the configuration: it threw away two thirds of the
    data and picked on validation noise, and the test number went DOWN rather
    than up -- 57.69 to 56.69 on covg -- which is what selecting on noise looks
    like. It also disagreed with select_arm on the same quantity, and the
    disagreement read as a mixed estimator in the paper rather than as a bug
    here.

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


def main(results_dir):
    rows = load(results_dir)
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
            a_d = per_subject(mrows, "S3p", rounds, how, cfg)
            b_d = per_subject(mrows, "S4", rounds, how, cfg)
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
    ra, rb = load(arm_dir), load(base_dir)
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
        return (per_subject(rows, "S3p", rounds, how, cfg),
                per_subject(rows, "S4", rounds, how, cfg))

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


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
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
        main(a.results_dir)
