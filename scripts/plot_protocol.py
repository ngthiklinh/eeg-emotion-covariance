"""The three cells, drawn as who trained on what.

The paper's newest claim -- that a cross-subject split on this dataset holds out
the viewer while leaving the film in training through everyone else -- currently
asks the reader to rebuild a 20 x 80 grid in their head from three paragraphs.
This draws it: one cell per (subject, clip), one panel per protocol, and a
single reading rule that the caption can state in a sentence.

  Look up the column above a test cell. Shaded means the model has already seen
  that film in other people. Hatched means nobody showed it that film.

Greyscale and hatching rather than colour: the figure has to survive a printed
page, and the distinction it carries is the whole point of the panel.

    python scripts/plot_protocol.py --out-dir docs/paper/fig
"""
import argparse
import os

#: Single-column IEEE text width, in inches. Same constant as plot_paper.py.
COL_W = 3.45

#: The grid drawn is a miniature: 4 subjects and 9 clips stand in for 20 and 80.
#: Small enough that a cell is legible at one column wide, large enough that
#: "one column is held out" reads as a column rather than as half the figure.
#: The row count also sets the panel's aspect, and with square cells a taller
#: grid pushes the figure past a printed column; four rows keep all three
#: panels on one page while still reading as "several others".
N_ROWS, N_CLIPS = 4, 9
#: The clip withheld from every subject's training data in the two matched
#: cells; it is the unseen cell's test clip.
HELD = N_CLIPS - 1
#: The seen cell's test clip, drawn from those that remain in training.
SEEN = 2

TRAIN, TEST, HIDDEN, UNUSED = "train", "test", "hidden", "unused"

STYLE = {
    TRAIN:  dict(facecolor="0.78", edgecolor="0.35", hatch=None),
    TEST:   dict(facecolor="0.15", edgecolor="0.15", hatch=None),
    HIDDEN: dict(facecolor="white", edgecolor="0.45", hatch="///"),
    UNUSED: dict(facecolor="white", edgecolor="0.82", hatch=None),
}

LABEL = {TRAIN: "in training", TEST: "scored", HIDDEN: "withheld from training",
         UNUSED: "not used"}


def layout(cell):
    """``{(row, col): role}`` for one panel.

    The training block is identical in all three panels except for the column
    the two matched cells withhold; only the bottom row -- the held-out
    subject -- changes. That is the point the figure exists to make, so it is
    built here rather than drawn three times by hand.
    """
    out = {}
    withheld = cell in ("seen", "unseen")
    for r in range(N_ROWS - 1):
        for c in range(N_CLIPS):
            out[(r, c)] = HIDDEN if (withheld and c == HELD) else TRAIN
    for c in range(N_CLIPS):
        if cell == "benchmark":
            out[(N_ROWS - 1, c)] = TEST
        elif cell == "seen":
            out[(N_ROWS - 1, c)] = TEST if c == SEEN else UNUSED
        else:
            out[(N_ROWS - 1, c)] = TEST if c == HELD else UNUSED
    return out


def panel(ax, cell, title):
    from matplotlib.patches import Rectangle

    for (r, c), role in layout(cell).items():
        ax.add_patch(Rectangle((c + 0.08, N_ROWS - 1 - r + 0.08), 0.84, 0.84,
                               linewidth=0.5, **STYLE[role]))
    # The reading rule, made visual: a dashed box down the scored column, so the
    # eye travels up it instead of along the row.
    if cell in ("seen", "unseen"):
        col = SEEN if cell == "seen" else HELD
        ax.add_patch(Rectangle((col - 0.02, -0.04), 1.04, N_ROWS + 0.08,
                               fill=False, edgecolor="0.15", linewidth=0.7,
                               linestyle=(0, (2, 1.6))))
    ax.set_xlim(-0.15, N_CLIPS + 0.15)
    ax.set_ylim(-0.15, N_ROWS + 0.15)
    # A cell is one person watching one film, so it is drawn square; the metaphor
    # does not survive being stretched into a bar.
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=6.6, loc="left", pad=2.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(-0.3, N_ROWS - 1.0, "others", fontsize=5.8, ha="right",
            va="center", color="0.3", rotation=90)
    ax.text(-0.3, 0.5, "held out", fontsize=5.8, ha="right", va="center",
            color="0.3")


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 1, figsize=(COL_W, COL_W * 1.12))
    for ax, (cell, title) in zip(axes, [
            ("benchmark", "(a) the benchmark's cell: every clip is scored"),
            ("seen", "(b) matched control: the scored clip was in training"),
            ("unseen", "(c) stimulus held out: nobody trained on it")]):
        panel(ax, cell, title)
    handles = [Patch(linewidth=0.5, label=LABEL[k], **STYLE[k])
               for k in (TRAIN, TEST, HIDDEN, UNUSED)]
    axes[-1].legend(handles=handles, fontsize=5.8, frameon=False, ncol=4,
                    loc="upper center", bbox_to_anchor=(0.5, -0.02),
                    handlelength=1.1, handletextpad=0.4, columnspacing=0.9)
    fig.subplots_adjust(hspace=0.36, left=0.15, right=0.99, top=0.94,
                        bottom=0.11)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="docs/paper/fig")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args(argv)

    try:
        import matplotlib
    except ImportError:
        return "matplotlib is not installed; pip install matplotlib"
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "serif", "text.usetex": False,
                                "pdf.fonttype": 42, "savefig.bbox": "tight",
                                "savefig.dpi": 300, "figure.dpi": 300,
                                "hatch.linewidth": 0.4})
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"protocol.{args.format}")
    figure(path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
