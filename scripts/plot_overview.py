"""Fig. 1: the system and the evaluation cells, drawn without numbers.

  (a) the system: one EEG window split into bands, two parallel lanes (DE
      above, covariance below) whose steps line up column by column, each step
      a small glyph with a short label, merging into one shared pipeline.
  (b) the three evaluation cells as subject-by-clip grids (plot_protocol's
      layouts), with the stimulus gap bracketed under the two matched cells.

The author asked on 2026-11-25 for a figure that shows rather than states: no
number is drawn (tests/test_plot_overview.py checks this); shapes and results
are in the text and tables. Colour follows the "Ocean Dusk" palette of the
academic-plotting guide: DE in blue, covariance (the only change) in coral,
the shared pipeline in teal.

    python scripts/plot_overview.py --out-dir docs/paper/fig
"""
import argparse
import importlib.util
import os

import numpy as np

#: Double-column IEEE text width, in inches (figure*).
PAGE_W = 7.16
W = 100.0
#: Heights of the three panels in drawing units (equal aspect with W).
H_A, H_B = 27.5, 21.0
GAP = 1.2

INK = "#1F2A33"
MUTED = "#5B6770"
DE_C = "#4477BB"
COV_C = "#E76F51"
PIPE_C = "#2A9D8F"
CELL_C = "#C98A1B"
TINT = {"a": "#F4F6F8", "b": "#FDF7EA"}

#: Grid roles, coloured; the semantics are those of plot_protocol.py.
GRID_STYLE = {
    "train":  dict(facecolor="#BFD3E6", edgecolor="white", hatch=None),
    "test":   dict(facecolor="#1D3557", edgecolor="white", hatch=None),
    "hidden": dict(facecolor="white", edgecolor=COV_C, hatch="////"),
    "unused": dict(facecolor="white", edgecolor="#D5DADF", hatch=None),
}

# ------------------------------------------------------------- content ------

#: Panel (a): the two lanes, column by column; each step is a glyph and a
#: short label. The figure carries no numbers (author, 2026-11-25): shapes and
#: results are in the text and tables.
LANE_DE = ["band power", "logarithm", "DE vector"]
LANE_COV = ["cross-spectrum", "shrink, matrix log", "upper-triangle vector"]
SHARED = ["LDS smoothing", "z-score per session", "MAET",
          "inner-validation selection"]
#: Panel (b): (key, layout name in plot_protocol, title, explanation).
CELLS = [
    ("s3",  "benchmark", "LOSO: the benchmark's protocol",
     "all clips in training and test"),
    ("s3p", "seen",      "LOSO-Seen: scored clip seen",
     "in training through the other subjects"),
    ("s4",  "unseen",    "LOSO-Unseen: scored clip unseen",
     "withheld from every subject's training"),
]
#: The bracket under panel (b): the gap compares exactly these two cells.
GAP_BRACKET = ("s3p", "s4")
GAP_TEXT = ("stimulus gap Δs = LOSO-Seen − LOSO-Unseen: same training set, "
            "only the scored clip's presence in training differs")
STATIC_LABELS = ("EEG window", "frequency bands", "emotion")


def drawn_text():
    """All text the figure draws, for the tests."""
    out = LANE_DE + LANE_COV + SHARED + list(STATIC_LABELS)
    out += [t + " " + e for _k, _n, t, e in CELLS] + [GAP_TEXT]
    return out


def _protocol():
    """plot_protocol.py, so the grids in (b) are its very layouts."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_protocol.py")
    spec = importlib.util.spec_from_file_location("plot_protocol", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------- drawing ------

def _box(ax, x, y, w, h, face="white", edge="#C9D1D8", lw=0.7, z=2, r=0.8):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))


def _arrow(ax, p, q, color=MUTED, lw=0.9):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7,
                                 linewidth=lw, color=color, zorder=4,
                                 shrinkA=0.4, shrinkB=0.4))


def _panel_frame(ax, h, key, label, title):
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.set_axis_off()
    _box(ax, 0.3, 0.3, W - 0.6, h - 0.6, face=TINT[key], edge="none", z=0, r=1.2)
    ax.text(1.5, h - 1.9, label, fontsize=7.6, weight="bold", color=INK, va="center")
    ax.text(4.4, h - 1.9, title, fontsize=7.0, color=INK, va="center")


def _eeg(ax, x0, x1, y0, color):
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 300)
    for i in range(4):
        sig = (0.45 * np.sin(2 * np.pi * (4 + 2 * i) * t + i)
               + 0.25 * np.sin(2 * np.pi * (15 + 3 * i) * t)
               + 0.12 * rng.standard_normal(t.size))
        ax.plot(x0 + (x1 - x0) * t, y0 + i * 1.35 + sig * 0.5, color=color,
                linewidth=0.45, zorder=3)


def _bands(ax, x, y, w, h):
    from matplotlib.patches import Rectangle
    cols = ["#264653", "#2A9D8F", "#8AB17D", "#E9C46A", "#F4A261"]
    bw = w / 5
    for i, c in enumerate(cols):
        ax.add_patch(Rectangle((x + i * bw + 0.1, y), bw - 0.2, h * (0.45 + 0.11 * i),
                               facecolor=c, edgecolor="none", zorder=3))
    for i, g in enumerate("δθαβγ"):
        ax.text(x + (i + 0.5) * bw, y - 0.75, g, fontsize=5.0, ha="center", va="center",
                color=MUTED)


def _heat(ax, x, y, cell, n, cmap, seed, triangle=False):
    from matplotlib import colormaps
    from matplotlib.patches import Rectangle
    cm = colormaps[cmap]
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.15, 0.85, size=(n, n))
    v = (v + v.T) / 2
    np.fill_diagonal(v, 0.95)
    for r in range(n):
        for c in range(n):
            blank = triangle and c < r
            ax.add_patch(Rectangle((x + c * cell, y + (n - 1 - r) * cell), cell, cell,
                                   facecolor="white" if blank else cm(v[r, c]),
                                   edgecolor="#E3E7EA" if blank else "white",
                                   linewidth=0.25, zorder=3))


def _strip(ax, x, y, cell, n, cmap, seed):
    from matplotlib import colormaps
    from matplotlib.patches import Rectangle
    cm = colormaps[cmap]
    v = np.random.default_rng(seed).uniform(0.2, 0.9, size=n)
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * cell), cell, cell, facecolor=cm(v[i]),
                               edgecolor="white", linewidth=0.25, zorder=3))


def _hstrip(ax, x, y, cell, n, cmap, seed, h=None):
    """A horizontal feature vector: n cells in a row."""
    from matplotlib import colormaps
    from matplotlib.patches import Rectangle
    cm = colormaps[cmap]
    v = np.random.default_rng(seed).uniform(0.25, 0.95, size=n)
    for i in range(n):
        ax.add_patch(Rectangle((x + i * cell, y), cell, h or cell, facecolor=cm(v[i]),
                               edgecolor="white", linewidth=0.3, zorder=3))


def _logcurve(ax, x, y, w, h, color):
    t = np.linspace(0.04, 1, 60)
    ax.plot(x + w * t, y + h * (np.log(t) - np.log(0.04)) / -np.log(0.04), color=color,
            linewidth=1.0, zorder=3)
    ax.plot([x, x + w], [y, y], color="#C9D1D8", linewidth=0.5, zorder=2)
    ax.plot([x, x], [y, y + h], color="#C9D1D8", linewidth=0.5, zorder=2)


def panel_a(ax):
    """The system: one window, two lanes of glyphs, one shared pipeline."""
    _panel_frame(ax, H_A, "a", "(a)", "System: only the input representation changes")
    mid = 12.6
    lab = dict(fontsize=5.6, ha="center", va="center", color=INK)
    # input window and bands
    _box(ax, 1.5, mid - 5.2, 10.8, 10.4)
    _eeg(ax, 2.4, 11.4, mid - 1.4, "#264653")
    ax.text(6.9, mid - 3.8, STATIC_LABELS[0], **lab)
    _arrow(ax, (12.3, mid), (13.8, mid))
    _box(ax, 13.8, mid - 5.2, 8.4, 10.4)
    _bands(ax, 14.8, mid - 1.6, 6.4, 5.2)
    ax.text(18.0, mid - 3.8, STATIC_LABELS[1], **lab)

    col_x = [26.0, 39.6, 53.2]
    bw, bh = 12.0, 8.2
    dy = 5.6
    fork_x = 24.0
    ax.plot([22.2, fork_x], [mid, mid], color=MUTED, linewidth=0.9, zorder=3)
    ax.plot([fork_x, fork_x], [mid - dy, mid + dy], color=MUTED, linewidth=0.9, zorder=3)
    lanes = [(LANE_DE, mid + dy, DE_C, "DE (baseline)"),
             (LANE_COV, mid - dy, COV_C, "covariance (the only change)")]
    for steps, y, color, tag in lanes:
        _arrow(ax, (fork_x, y), (col_x[0], y), color=MUTED)
        ax.text(col_x[0], y + (bh / 2 + 0.9 if y > mid else -bh / 2 - 0.9), tag,
                fontsize=6.0, weight="bold", color=color, va="center")
        for i, (label, x) in enumerate(zip(steps, col_x)):
            _box(ax, x, y - bh / 2, bw, bh, edge=color, lw=1.1)
            ax.text(x + bw / 2, y - bh / 2 + 1.2, label, fontsize=5.4, ha="center",
                    va="center", color=INK, zorder=4)
            if i < len(steps) - 1:
                _arrow(ax, (x + bw, y), (col_x[i + 1], y), color=color)
        gy = y - bh / 2 + 2.4                       # glyph area above the label
        if color == DE_C:
            _strip(ax, col_x[0] + 3.0, gy, 0.62, 8, "Blues", 3)          # one per channel
            _hstrip(ax, col_x[0] + 4.8, gy + 2.0, 0.62, 8, "Blues", 4, h=0.62)
            _logcurve(ax, col_x[1] + 3.2, gy + 0.2, 5.6, 4.4, DE_C)
            _hstrip(ax, col_x[2] + 2.6, gy + 1.8, 0.85, 8, "Blues", 5)   # short vector
        else:
            _heat(ax, col_x[0] + 3.7, gy, 0.62, 7, "Oranges", 31)
            _heat(ax, col_x[1] + 3.7, gy, 0.62, 7, "Purples", 32)
            ax.text(col_x[1] + 2.2, gy + 2.2, "log", fontsize=5.0, ha="center",
                    va="center", color=COV_C, style="italic", zorder=4)
            _heat(ax, col_x[2] + 0.8, gy, 0.62, 7, "Purples", 32, triangle=True)
            _arrow(ax, (col_x[2] + 5.4, gy + 2.2), (col_x[2] + 6.6, gy + 2.2), color=COV_C,
                   lw=0.6)
            _strip(ax, col_x[2] + 7.4, gy - 0.1, 0.35, 13, "Purples", 6)  # long vector

    # merge into the shared pipeline
    px, pw = 69.0, 20.0
    merge_x = 67.2
    for y in (mid + dy, mid - dy):
        ax.plot([col_x[2] + bw, merge_x], [y, y], color=MUTED, linewidth=0.9, zorder=3)
    ax.plot([merge_x, merge_x], [mid - dy, mid + dy], color=MUTED, linewidth=0.9, zorder=3)
    _arrow(ax, (merge_x, mid), (px, mid), color=MUTED)
    step_h, step_gap = 2.8, 0.9
    height = 2.4 + len(SHARED) * step_h + (len(SHARED) - 1) * step_gap + 0.8
    top = mid + height / 2
    _box(ax, px, top - height, pw, height, edge=PIPE_C, lw=1.0)
    ax.text(px + pw / 2, top - 1.2, "identical for both inputs", fontsize=5.6,
            ha="center", va="center", color=PIPE_C, weight="bold")
    yy = top - 2.4
    for i, step in enumerate(SHARED):
        _box(ax, px + 0.9, yy - step_h, pw - 1.8, step_h, face="#E7F4F2", edge="none", z=3)
        ax.text(px + pw / 2, yy - step_h / 2, step, fontsize=5.5, ha="center",
                va="center", color=INK, zorder=4)
        yy -= step_h
        if i < len(SHARED) - 1:
            _arrow(ax, (px + pw / 2, yy), (px + pw / 2, yy - step_gap), color=PIPE_C, lw=0.7)
            yy -= step_gap
    _arrow(ax, (px + pw, mid), (91.2, mid), color=MUTED)
    _box(ax, 91.2, mid - 3.4, 7.6, 6.8, face="#264653", edge="none")
    for k, c in enumerate(["#F4A261", "#E9C46A", "#8AB17D", "#2A9D8F"]):
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(
            (93.0 + k * 1.3, mid + 0.9), 0.5, facecolor=c, edgecolor="none", zorder=4))
    ax.text(95.0, mid - 1.6, STATIC_LABELS[2], fontsize=5.6, ha="center", va="center",
            color="white", weight="bold", zorder=4)


def panel_b(ax):
    """How it is scored: three grids, the gap bracketed under the matched two."""
    from matplotlib.patches import Rectangle
    pp = _protocol()
    _panel_frame(ax, H_B, "b", "(b)", "Evaluation: each representation is scored in three cells")
    cell = 2.0
    gw, gh = pp.N_CLIPS * cell, pp.N_ROWS * cell
    centres = [14.0, 40.5, 67.0]
    gy = 5.6
    pos = {}
    for (key, name, title, expl), cx in zip(CELLS, centres):
        gx = cx - gw / 2
        ax.text(cx, gy + gh + 3.0, title, fontsize=6.0, ha="center", va="center",
                weight="bold", color=INK)
        ax.text(cx, gy + gh + 1.3, expl, fontsize=5.0, ha="center", va="center",
                color=MUTED)
        for (r, c), role in pp.layout(name).items():
            ax.add_patch(Rectangle((gx + c * cell, gy + (pp.N_ROWS - 1 - r) * cell),
                                   cell, cell, linewidth=0.4, zorder=3, **GRID_STYLE[role]))
        scored = {"benchmark": [], "seen": [pp.SEEN], "unseen": [pp.HELD]}[name]
        for c in scored:
            ax.add_patch(Rectangle((gx + c * cell - 0.2, gy - 0.2), cell + 0.4, gh + 0.4,
                                   fill=False, edgecolor=INK, linewidth=0.6,
                                   linestyle=(0, (2, 1.2)), zorder=4))
        ax.text(gx - 0.5, gy + cell / 2, "held-out\nsubject", fontsize=4.4, ha="right",
                va="center", color=MUTED, linespacing=1.1)
        ax.text(gx - 0.5, gy + 2.5 * cell, "other\nsubjects", fontsize=4.4, ha="right",
                va="center", color=MUTED, linespacing=1.1)
        pos[key] = (gx, gw)
    a, b = GAP_BRACKET
    x0 = pos[a][0]
    x1 = pos[b][0] + pos[b][1]
    yb = gy - 1.6
    ax.plot([x0, x0, x1, x1], [yb + 0.7, yb, yb, yb + 0.7], color=COV_C, linewidth=0.9,
            zorder=3)
    ax.text((x0 + x1) / 2, yb - 1.4, GAP_TEXT, fontsize=5.4, ha="center", va="center",
            color=COV_C, weight="bold")
    lx = 84.0
    for i, (role, label) in enumerate([("train", "in training"), ("test", "scored"),
                                       ("hidden", "withheld from all"),
                                       ("unused", "not used")]):
        yy = gy + gh - 0.5 - i * 2.1
        ax.add_patch(Rectangle((lx, yy - 0.6), 1.2, 1.2, linewidth=0.4, zorder=3,
                               **GRID_STYLE[role]))
        ax.text(lx + 1.8, yy, label, fontsize=5.0, va="center", color=INK)
    ax.text(lx, gy - 0.6, "rows: subjects\ncolumns: clips", fontsize=4.6, color=MUTED,
            va="center", linespacing=1.15)


def figure(path):
    import matplotlib.pyplot as plt

    total = H_A + H_B + GAP
    fig = plt.figure(figsize=(PAGE_W, PAGE_W * total / W))
    y = total
    for h, draw in ((H_A, panel_a), (H_B, panel_b)):
        y -= h
        ax = fig.add_axes([0, y / total, 1, h / total])
        draw(ax)
        y -= GAP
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
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "text.usetex": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "savefig.dpi": 300, "figure.dpi": 300, "hatch.linewidth": 0.45})
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"overview.{args.format}")
    figure(path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
