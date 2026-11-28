"""Fig. 3, three datasets: seen against unseen clips, DE and covariance.

The single-panel version (plot_paper.figure_two) drew SEED-VII only. After the
port to FACED and EmoEEG-MC the paper's RQ2 is answered on three datasets, so
this figure draws one panel per dataset with the same encoding: one line per
representation from LOSO-Seen to LOSO-Unseen, 95 % bootstrap intervals over
subjects, chance shaded, and at the end of each line the points lost and the
share of above-chance accuracy kept.

The per-subject accuracies come from the result directories on the GPU host,
dumped by scripts/dump_pair.py into docs/port/out/gap_<dataset>.json:

    SEED-VII   results/kdg_base, results/covg
    FACED      results/port/faced/{de_pair,cov_pair}
    EmoEEG-MC  results/port/emoeegmc/{de_pair,cov_pair}

Retention uses read_gap.retention (subjects at or below chance on seen clips
are dropped and counted), so the numbers drawn are those of Table I.
tests/test_plot_gap3.py checks every drawn number against main.tex.

    python scripts/plot_gap3.py --out-dir docs/paper/fig
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from read_gap import retention  # noqa: E402
from seedvii.stats import bootstrap_ci  # noqa: E402

#: Double-column IEEE text width, in inches (figure*).
PAGE_W = 7.16
INK = "#1F2A33"
MUTED = "#5B6770"
GRID = "#EEF1F3"
DE_C = "#4477BB"
COV_C = "#E76F51"

#: (key, title, number of classes, chance label).
DATASETS = [
    ("seedvii", "SEED-VII (20 subjects, 7 classes)", 7, "chance, 1 in 7"),
    ("faced", "FACED (123 subjects, 9 classes)", 9, "chance, 1 in 9"),
    ("emoeegmc", "EmoEEG-MC (56 subjects, 7 classes)", 7, "chance, 1 in 7"),
]
#: Retention is drawn only where it can be read (Table I): on EmoEEG-MC up to
#: 20 of 56 subjects are at or below chance on seen clips.
READABLE = {"seedvii": True, "faced": True, "emoeegmc": False}
Y_TOP = 66.0


def summarise(dump, n_classes):
    """Per representation: means, intervals, gap, retention, dropped count."""
    chance = 100.0 / n_classes
    out = {}
    for rep in ("de", "cov"):
        s, u = dump[f"{rep}_S3p"], dump[f"{rep}_S4"]
        common = sorted(set(s) & set(u))
        xs, xu = [s[c] for c in common], [u[c] for c in common]
        rho, dropped = retention({c: s[c] for c in common},
                                 {c: u[c] for c in common}, chance)
        out[rep] = {"seen": sum(xs) / len(xs), "seen_ci": bootstrap_ci(xs),
                    "unseen": sum(xu) / len(xu), "unseen_ci": bootstrap_ci(xu),
                    "gap": sum(a - b for a, b in zip(xs, xu)) / len(xs),
                    "rho": 100 * sum(rho.values()) / len(rho) if rho else None,
                    "dropped": len(dropped), "n": len(common)}
    return out


def labels(key, g):
    """The text at the end of each line, keyed by representation."""
    out = {}
    for rep, name in (("cov", "covariance"), ("de", "DE")):
        r = g[rep]
        lines = [f"{name}, {r['unseen']:.1f}%", f"{r['gap']:.1f} points lower"]
        if READABLE[key]:
            lines.append(f"keeps {r['rho']:.1f}% of margin")
        else:
            lines.append("retention not readable")
        out[rep] = "\n".join(lines)
    return out


def drawn_text(summaries):
    """All data-bearing text the figure draws, for the tests."""
    out = []
    for key, title, _n, chance_label in DATASETS:
        g = summaries[key]
        out += [title, chance_label]
        out += [f"{g[r]['seen']:.1f}%" for r in ("de", "cov")]
        out += list(labels(key, g).values())
    return out


def _dodge(ys, min_gap):
    """Spread label positions so that neighbours are at least min_gap apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + min_gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def _quiet_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, length=2.5, labelsize=7)


def panel(ax, key, title, n_classes, chance_label, g, first):
    chance = 100.0 / n_classes
    ax.axhspan(0, chance, color=GRID, lw=0, zorder=0)
    ax.text(0.5, chance / 2, chance_label, ha="center", va="center", fontsize=6.3,
            color=MUTED)
    text = labels(key, g)
    reps = (("cov", COV_C), ("de", DE_C))
    end_y = _dodge([g[r]["unseen"] for r, _c in reps], 11.5)
    start_y = _dodge([g[r]["seen"] for r, _c in reps], 3.2)
    for (rep, colour), ye, ys in zip(reps, end_y, start_y):
        r = g[rep]
        err = [[r["seen"] - r["seen_ci"][0], r["unseen"] - r["unseen_ci"][0]],
               [r["seen_ci"][1] - r["seen"], r["unseen_ci"][1] - r["unseen"]]]
        ax.errorbar((0, 1), (r["seen"], r["unseen"]), yerr=err, color=colour, lw=1.5,
                    marker="o", ms=4.5, mec="white", mew=0.6, elinewidth=0.9,
                    capsize=2.3, zorder=3)
        ax.text(-0.09, ys, f"{r['seen']:.1f}%", ha="right", va="center",
                fontsize=6.3, color=INK)
        ax.text(1.09, ye, text[rep], ha="left", va="center", fontsize=6.0,
                color=INK, linespacing=1.2)
    ax.set_title(title, fontsize=7.5, color=INK, pad=4)
    ax.set_xticks((0, 1))
    ax.set_xticklabels(("LOSO-Seen\nseen via others", "LOSO-Unseen\nnever seen"),
                       fontsize=6.5)
    ax.set_xlim(-0.42, 2.25)
    ax.set_ylim(0, Y_TOP)
    if first:
        ax.set_ylabel("accuracy on the held-out subject (%)", fontsize=7.5, color=INK)
    _quiet_axes(ax)
    ax.tick_params(axis="x", length=0)


def figure(summaries, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, PAGE_W * 0.36), sharey=True)
    for i, ((key, title, n, chance_label), ax) in enumerate(zip(DATASETS, axes)):
        panel(ax, key, title, n, chance_label, summaries[key], i == 0)
    fig.text(0.5, 0.005, "the scored clip was", ha="center", va="bottom",
             fontsize=7.5, color=INK)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def load_all(dump_dir):
    out = {}
    for key, _t, n, _c in DATASETS:
        with open(os.path.join(dump_dir, f"gap_{key}.json")) as f:
            out[key] = summarise(json.load(f), n)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", default=os.path.join(_HERE, "..", "docs", "port", "out"))
    ap.add_argument("--out-dir", default="docs/paper/fig")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "text.usetex": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "savefig.dpi": 300, "figure.dpi": 300})
    summaries = load_all(args.dumps)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"stimulus-gap.{args.format}")
    figure(summaries, path)
    print(f"wrote {path}")
    for key, *_ in DATASETS:
        for rep in ("de", "cov"):
            r = summaries[key][rep]
            rho = "n/a" if r["rho"] is None else f"{r['rho']:.2f}"
            print(f"  {key:9s} {rep:4s} seen {r['seen']:6.2f} unseen {r['unseen']:6.2f} "
                  f"gap {r['gap']:6.2f} rho {rho} dropped {r['dropped']}/{r['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
