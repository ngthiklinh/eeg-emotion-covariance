"""Fig. 5: the channel-drop ablation drawn on the scalp.

Fig. 4 raises the worry that the class-separating coupling sits where eye and
muscle artifacts live; Table IV answers it by removing those electrodes and
recomputing both representations.  This figure puts the answer beside the
worry: one row per montage, a head showing which electrodes are gone, boxed in
Fig. 4's colours, and the DE and covariance accuracies joined as in Fig. 2.

The numbers are Table IV's, written here once and checked against main.tex by
tests/test_plot_channel_drop.py, the same contract as the overview figure.
Only the electrode positions are read, so the figure renders wherever the
montage file is.

    python scripts/plot_channel_drop.py \\
        --locs ~/eeg/MAET_official/EEG_feature_extractor/channel_62_pos.locs \\
        --out-dir docs/paper/fig
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

import plot_brain as pb  # noqa: E402
from seedvii.montage import CHANNEL_GROUPS, channel_indices, load_locs  # noqa: E402

COL_W = 3.45
#: The overview's colours: DE blue and covariance coral as in Figs. 1-3, and
#: each removed group in the colour Fig. 4 boxes it with.
INK = "#1F2A33"
MUTED = "#5B6770"
RULE = "#C9D1D8"
GRID = "#EEF1F3"
DE_C = "#4477BB"
COV_C = "#E76F51"
GROUP_COLOUR = dict(zip(("frontal", "temporal"), pb.GROUP_COLOUR))

#: Table IV, cell S3, one seed, one fixed configuration:
#: (groups removed, row title, electrodes left, DE %, covariance %, gain).
#: The gain is the paired mean difference the table prints, not cov - DE
#: rounded, which can differ in the last digit.
ROWS = [
    ((), "All 62 electrodes", 62, 42.30, 56.37, 14.07),
    (("frontal",), "Without the 14 frontal electrodes", 48, 42.33, 54.22, 11.89),
    (("temporal",), "Without the 6 temporal electrodes", 56, 41.42, 56.43, 15.02),
    (("frontal", "temporal"), "Without both groups, 42 electrodes left", 42, 39.55, 52.69, 13.14),
]

#: Accuracy range drawn, in percent.  Wide enough for the labels either side.
X_RANGE = (30.0, 67.0)


def drawn_numbers():
    """Every number the figure prints, as main.tex should state it."""
    out = []
    for _, title, n, de, cov, gain in ROWS:
        out += [str(n), f"{de:.2f}", f"{cov:.2f}", f"{gain:.2f}"]
        out += [w for w in title.split() if w.isdigit()]
    return out


def _scalp(ax, xy, locs, drop):
    """Kept electrodes as ink dots, removed ones as crosses in their group's
    colour inside the same box Fig. 4 draws."""
    gone = set()
    for g in drop:
        idx = channel_indices(locs, CHANNEL_GROUPS[g])
        gone |= set(idx)
        ax.scatter(xy[idx, 0], xy[idx, 1], s=6, marker="x",
                   color=GROUP_COLOUR[g], linewidths=0.6, zorder=3)
        pb._group_box(ax, xy, idx, GROUP_COLOUR[g])
    keep = [i for i in range(len(locs)) if i not in gone]
    ax.scatter(xy[keep, 0], xy[keep, 1], s=2.0, color=INK, linewidths=0,
               zorder=3)
    pb._head(ax, lw=0.6)


def figure(locs, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    xy = pb.disc(locs)
    xy = xy * (0.93 / max(1e-9, np.abs(xy).max()))
    lo, hi = X_RANGE
    gain_x = hi - 0.5

    fig = plt.figure(figsize=(COL_W, COL_W * 0.95))
    gs = fig.add_gridspec(len(ROWS), 2, width_ratios=(1.0, 3.3), hspace=0.25,
                          wspace=0.04, left=0.01, right=0.99, top=0.9,
                          bottom=0.13)
    for k, (drop, title, _, de, cov, gain) in enumerate(ROWS):
        _scalp(fig.add_subplot(gs[k, 0]), xy, locs, drop)

        ax = fig.add_subplot(gs[k, 1])
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.plot([de, cov], [0, 0], color=RULE, lw=1.6, solid_capstyle="round",
                zorder=1)
        ax.scatter([de], [0], s=28, color=DE_C, edgecolor="white",
                   linewidths=0.5, zorder=3)
        ax.scatter([cov], [0], s=28, color=COV_C, edgecolor="white",
                   linewidths=0.5, zorder=3)
        ax.text(de - 0.9, 0, f"{de:.2f}", ha="right", va="center",
                fontsize=6.5, color=INK)
        ax.text(cov + 0.9, 0, f"{cov:.2f}", ha="left", va="center",
                fontsize=6.5, color=INK)
        ax.text(gain_x, 0, f"+{gain:.2f}", ha="right", va="center",
                fontsize=7, color=INK, fontweight="bold")
        ax.text(lo + 0.3, 0.62, title, ha="left", va="bottom", fontsize=6.5,
                color=INK)
        if k == 0:
            ax.text(gain_x, 0.62, "gain", ha="right", va="bottom",
                    fontsize=6.5, color=MUTED)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.7, 1.25)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.tick_params(axis="x", colors=MUTED, labelcolor=INK, width=0.6,
                       length=2.5, labelsize=7)
        if k < len(ROWS) - 1:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0, labelbottom=False)
        else:
            ax.set_xlabel("accuracy on the held-out subject (%)", fontsize=8,
                          color=INK)

    handles = [Line2D([], [], ls="", marker="o", ms=4.5, color=DE_C,
                      label="DE, the released feature"),
               Line2D([], [], ls="", marker="o", ms=4.5, color=COV_C,
                      label="covariance")]
    leg = fig.legend(handles=handles, loc="upper center", ncol=2,
                     frameon=False, fontsize=6.5, bbox_to_anchor=(0.6, 1.0),
                     handletextpad=0.2, columnspacing=1.2)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locs", required=True, help="the 62-channel .locs file")
    ap.add_argument("--out-dir", default="docs/paper/fig")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args(argv)

    try:
        import matplotlib
    except ImportError:
        return "matplotlib is not installed; pip install matplotlib"
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "serif",
                                "font.serif": ["Times New Roman", "STIXGeneral",
                                               "DejaVu Serif"],
                                "pdf.fonttype": 42, "savefig.bbox": "tight",
                                "savefig.pad_inches": 0.02,
                                "savefig.dpi": 300, "figure.dpi": 300})
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"channel-drop.{args.format}")
    figure(load_locs(args.locs), path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
