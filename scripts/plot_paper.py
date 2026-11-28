"""The paper's two result figures, and the numbers in them, from one pass.

One pass matters.  The S3'/S4 means in the draft came from the estimator reader
while their paired differences came from the arm reader, and the two disagreed in
the second decimal.  Everything here -- both figures and the table dumped with
``--json`` -- is computed from the same per-subject values, so a figure and a
sentence can no longer drift apart.

Fig. 2 answers the first half of RQ2 and Fig. 3 answers RQ1 together with
the second half of RQ2, and both wear the two colours of the overview figure:
DE blue, covariance coral.  A reader who has seen Fig. 1
knows which is which before reading a legend.

  Fig. 2  RQ2, cell S3.  One row per subject, DE and covariance joined by a
          line.  The question is whether every subject moves or a few pull the
          mean, and twenty rows answer it at a glance.
  Fig. 3  RQ1 and RQ2, cells S3' and S4.  Both representations on seen and on unseen
          clips, with chance drawn.  It carries both readings of the stimulus
          gap: covariance loses more points but keeps more of its accuracy
          above chance.

The table printed at the end also carries the two controls, whose numbers the
text quotes without a figure.

    python scripts/plot_paper.py --out-dir docs/paper/fig --json
"""
import argparse
import functools
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from read_arm import load, modal_seeds, pick_method  # noqa: E402
from read_gap import CHANCE, retention  # noqa: E402
from seedvii.stats import bootstrap_ci, paired_test  # noqa: E402

#: Single-column IEEE text width, in inches.
COL_W = 3.45

#: The overview figure's colours (plot_overview.py): DE blue and covariance
#: coral are its two input lanes. The pair passes the dataviz validator (CVD
#: Delta E 18.2, normal 28.2, both above 3:1 on white).
INK = "#1F2A33"
MUTED = "#5B6770"
RULE = "#C9D1D8"
GRID = "#EEF1F3"
DE_C = "#4477BB"
COV_C = "#E76F51"

#: The configurations inner validation chose for the two full-grid arms. Without
#: them a directory holding 18 configurations averages over all 18 -- the grid
#: mean -- and the figure would report 41.70 -> 55.77 beside a table reporting
#: 42.30 -> 56.77. Both are true and they are different estimators; the paper
#: quotes the validated one, so the figures must draw the same.
HP = {"results/win800lds": "d64_lr3e-05_wd0.0001",
      "results/cov_grid": "d64_lr0.0003_wd0.1"}

#: Fig. 2 reads cell S3 at the configurations inner validation chose.
S3_ARMS = ("results/win800lds", "results/cov_grid")
#: Fig. 3 reads the matched cells, which share one training block per round.
GAP_ARMS = ("results/kdg_base", "results/covg")

#: (label, baseline dir, arm dir, cell).  The three cells of the main table,
#: then the two controls that say what the gain is not.  Printed, not drawn.
ROWS = [
    ("LOSO         new subject",        *S3_ARMS,                           "S3"),
    ("LOSO-Seen    seen clips",         *GAP_ARMS,                          "S3p"),
    ("LOSO-Unseen  unseen clips",       *GAP_ARMS,                          "S4"),
    ("vs channel shuffle",     "results/cov9shuf",  "results/cov9",     "S3"),
    ("whitened DE",            "results/base9",     "results/coral9",   "S3"),
]


@functools.lru_cache(maxsize=None)
def arm(results_dir, cell, root=".", metric="accuracy", seeds=None):
    """``({subject: accuracy}, seed_set)`` for one results directory.

    A directory that holds a whole grid is read at the configuration inner
    validation chose for it, not averaged across the grid: those are two
    different estimators and the paper quotes the first.

    Cached, and it announces itself.  The first three rows of the printed table
    are the cells the two figures draw, so without the cache the largest
    directories were parsed twice over; and a run that printed nothing for minutes was
    interrupted as hung when it was only reading.  The line goes to stderr so
    that ``--json`` output stays clean.
    """
    print(f"  reading {results_dir} [{cell}]"
          + (f" seeds {','.join(sorted(seeds))}" if seeds else ""),
          file=sys.stderr, flush=True)
    by_method, sds = load(os.path.join(root, results_dir), cell, metric,
                          hp=HP.get(results_dir), with_seeds=True, seeds=seeds)
    name, vals = pick_method(by_method, None)
    if vals is None:
        raise SystemExit(f"{results_dir} ({cell}): no single method to read "
                         f"({sorted(by_method)})")
    return vals, frozenset(str(x) for x in modal_seeds(sds[name]))


def paired(base_dir, arm_dir, cell, root="."):
    """Mean of each side, the paired difference and its interval, one pass.

    Both sides are read over the seeds they SHARE.  base9 carries six draws
    from the distillation round and every arm compared against it carries
    three; reading each over whatever it holds puts a quieter estimate on one
    side of a paired difference than the other, and nothing in the figure would
    show it.  The seeds actually used are returned with the row and printed.
    """
    a, sa = arm(base_dir, cell, root)
    b, sb = arm(arm_dir, cell, root)
    seeds = sa & sb
    if not seeds:
        raise SystemExit(f"{base_dir} vs {arm_dir} ({cell}): no shared seed "
                         f"({sorted(sa)} against {sorted(sb)})")
    if sa != sb:
        a, _ = arm(base_dir, cell, root, seeds=seeds)
        b, _ = arm(arm_dir, cell, root, seeds=seeds)
    common = sorted(set(a) & set(b))
    if not common:
        raise SystemExit(f"{base_dir} vs {arm_dir} ({cell}): no shared subjects")
    xa, xb = [a[s] for s in common], [b[s] for s in common]
    t = paired_test(xb, xa)
    return {"cell": cell, "n": len(common),
            "subjects": common, "seeds": ",".join(sorted(seeds)),
            "base": sum(xa) / len(xa), "arm": sum(xb) / len(xb),
            "base_by_subject": xa, "arm_by_subject": xb,
            "diff": t["mean_diff"], "lo": t["ci_lo"], "hi": t["ci_hi"],
            "p": t["p"], "up": sum(1 for i, j in zip(xb, xa) if i > j)}


def stimulus_gap(seen, unseen):
    """Per representation: the two means, their intervals, the gap, retention.

    ``seen`` and ``unseen`` are ``paired`` rows for S3' and S4 over the same
    directories.  Retention is read_gap's -- per subject, then averaged -- so
    the number Fig. 3 writes is the number the text quotes.  Subjects at or
    below chance on seen clips are dropped there and counted here.
    """
    out = {}
    for side in ("base", "arm"):
        s = dict(zip(seen["subjects"], seen[f"{side}_by_subject"]))
        u = dict(zip(unseen["subjects"], unseen[f"{side}_by_subject"]))
        common = sorted(set(s) & set(u))
        xs, xu = [s[c] for c in common], [u[c] for c in common]
        rho, dropped = retention({c: s[c] for c in common},
                                 {c: u[c] for c in common}, CHANCE)
        out[side] = {"seen": sum(xs) / len(xs), "seen_ci": bootstrap_ci(xs),
                     "unseen": sum(xu) / len(xu), "unseen_ci": bootstrap_ci(xu),
                     "gap": sum(a - b for a, b in zip(xs, xu)) / len(xs),
                     "rho": 100 * sum(rho.values()) / len(rho) if rho else None,
                     "dropped": len(dropped), "n": len(common)}
    return out


def _quiet_axes(ax):
    """Recessive frame: muted spines and ticks, ink tick labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, length=2.5,
                   labelsize=7)


def figure_one(row, path):
    """Fig. 2: cell S3, one row per subject, DE and covariance joined.

    Sorted by DE accuracy so the rows read as a ladder; the grey join is that
    subject's own gain.  Chance is shaded and labelled in words, and the key
    carries the two means, so a reader new to the benchmark needs nothing else.
    Mean lines were tried and dropped: they ran through the key.
    """
    import matplotlib.pyplot as plt

    de, cov = row["base_by_subject"], row["arm_by_subject"]
    order = sorted(range(len(de)), key=lambda i: de[i])
    n = len(order)
    hi = max(cov + de) + 6
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.92))
    ax.axvspan(0, CHANCE, color=GRID, lw=0, zorder=0)
    ax.text(CHANCE / 2, n / 2, "below chance (1 in 7)", rotation=90, ha="center",
            va="center", fontsize=6.5, color=MUTED)
    for y, i in enumerate(order):
        ax.plot([de[i], cov[i]], [y, y], color=RULE, lw=1.4,
                solid_capstyle="round", zorder=1)
    ax.scatter([de[i] for i in order], range(n), s=20, color=DE_C,
               edgecolor="white", linewidth=0.5, zorder=3,
               label=f"DE, the released feature (mean {row['base']:.1f}%)")
    ax.scatter([cov[i] for i in order], range(n), s=20, color=COV_C,
               edgecolor="white", linewidth=0.5, zorder=3,
               label=f"covariance (mean {row['arm']:.1f}%)")
    # Top left is empty by construction: the rows are sorted by DE, so the top
    # rows sit far to the right.  The key and the one-line summary go there.
    left = CHANCE / hi + 0.02
    leg = ax.legend(fontsize=6.5, loc="upper left", frameon=False,
                    bbox_to_anchor=(left, 1.0), handletextpad=0.2,
                    borderaxespad=0.2, labelspacing=0.4)
    for t in leg.get_texts():
        t.set_color(INK)
    ax.text(CHANCE + 0.02 * hi + 1.0, n + 0.3,
            f"covariance is higher for {row['up']} of {n} subjects",
            ha="left", va="bottom", fontsize=6.5, color=INK)
    ax.set_xlim(0, hi)
    ax.set_ylim(-0.8, n + 4.4)
    ax.set_yticks([])
    ax.set_ylabel("test subjects, sorted by DE accuracy", fontsize=8,
                  color=INK)
    ax.set_xlabel("accuracy on the held-out subject (%)", fontsize=8, color=INK)
    _quiet_axes(ax)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def figure_two(gap, path):
    """Fig. 3: seen against unseen clips, DE and covariance, chance drawn.

    One short line per representation, from the cell where the scored clip was
    in training through other subjects to the cell where nobody trained on it.
    The end of each line says how many points it lost and what share of its
    above-chance accuracy it kept, because the paper's argument is that these
    two readings of the same drop disagree.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.8))
    top = max(g["seen_ci"][1] for g in gap.values()) + 6
    ax.axhspan(0, CHANCE, color=GRID, lw=0, zorder=0)
    ax.text(0.5, CHANCE / 2, "below chance (1 in 7)", ha="center", va="center",
            fontsize=6.5, color=MUTED)
    for side, colour, name in (("arm", COV_C, "covariance"), ("base", DE_C, "DE")):
        g = gap[side]
        ys = (g["seen"], g["unseen"])
        err = [[g["seen"] - g["seen_ci"][0], g["unseen"] - g["unseen_ci"][0]],
               [g["seen_ci"][1] - g["seen"], g["unseen_ci"][1] - g["unseen"]]]
        ax.errorbar((0, 1), ys, yerr=err, color=colour, lw=1.6, marker="o",
                    ms=5, mec="white", mew=0.6, elinewidth=0.9, capsize=2.5,
                    zorder=3)
        ax.text(-0.09, g["seen"], f"{g['seen']:.1f}%", ha="right", va="center",
                fontsize=6.5, color=INK)
        kept = "" if g["rho"] is None else f"\nkeeps {g['rho']:.1f}% of its margin over chance"
        ax.text(1.09, g["unseen"],
                f"{name}, {g['unseen']:.1f}%\n{g['gap']:.1f} points lower{kept}",
                ha="left", va="center", fontsize=6.5, color=INK, linespacing=1.25)
    ax.set_xticks((0, 1))
    ax.set_xticklabels(("seen in training\nvia other subjects (LOSO-Seen)",
                        "never seen\nin training (LOSO-Unseen)"), fontsize=7)
    ax.set_xlabel("the scored clip was", fontsize=8, color=INK)
    ax.set_xlim(-0.45, 2.5)
    ax.set_ylim(0, top)
    ax.set_ylabel("accuracy on the held-out subject (%)", fontsize=8, color=INK)
    _quiet_axes(ax)
    ax.tick_params(axis="x", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="where results/ lives")
    ap.add_argument("--out-dir", default="docs/paper/fig")
    ap.add_argument("--json", action="store_true",
                    help="also print every number the figures draw, so the text "
                         "can be checked against the same pass")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args(argv)

    try:
        import matplotlib
    except ImportError:
        return ("matplotlib is not installed in this environment; "
                "pip install matplotlib")
    matplotlib.use("Agg")
    # STIXGeneral ships with matplotlib: a machine without Times New Roman still
    # sets Times-like text, not the wider DejaVu Serif that made labels collide.
    matplotlib.rcParams.update({"font.family": "serif",
                                "font.serif": ["Times New Roman", "STIXGeneral",
                                               "DejaVu Serif"],
                                "text.usetex": False, "pdf.fonttype": 42,
                                "savefig.bbox": "tight", "savefig.dpi": 300,
                                "figure.dpi": 300})

    os.makedirs(args.out_dir, exist_ok=True)
    s3 = paired(*S3_ARMS, "S3", args.root)
    gap = stimulus_gap(paired(*GAP_ARMS, "S3p", args.root),
                       paired(*GAP_ARMS, "S4", args.root))
    table = [dict(paired(b, a, c, args.root), label=lab) for lab, b, a, c in ROWS]

    f1 = os.path.join(args.out_dir, f"per-subject.{args.format}")
    f2 = os.path.join(args.out_dir, f"stimulus-gap.{args.format}")
    figure_one(s3, f1)
    figure_two(gap, f2)
    print(f"wrote {f1}\nwrote {f2}")

    for side, name in (("base", "DE"), ("arm", "covariance")):
        g = gap[side]
        rho = "n/a" if g["rho"] is None else f"{g['rho']:.2f} %"
        print(f"  gap {name:10s} seen {g['seen']:6.2f}  unseen {g['unseen']:6.2f}"
              f"  gap {g['gap']:6.2f}  retention {rho}"
              f"  ({g['dropped']} of {g['n']} dropped at chance)")
    for r in table:
        print(f"  {r['label']:22s} {r['base']:6.2f} -> {r['arm']:6.2f}   "
              f"{r['diff']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  "
              f"p={r['p']:.4f}  {r['up']}/{r['n']}  seeds {r['seeds']}")
    if args.json:
        print(json.dumps([{k: v for k, v in r.items()
                           if k not in ("base_by_subject", "arm_by_subject",
                                        "subjects")}
                          for r in table], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
