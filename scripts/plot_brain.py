"""Where on the scalp the covariance information sits, and between which pairs.

Three figures, all from data already on disk -- no GPU, no new runs.

  Figure A  a scalp map: how strongly each electrode's covariance entries
            separate the seven emotions.
  Figure B  a connection circle: the strongest electrode PAIRS, which is the
            part DE cannot express at all.
  Figure C  accuracy per emotion, DE against covariance, from the per-class
            accuracies every result row already carries.

What the statistic is, stated plainly because the figures are descriptive and a
reader should not mistake them for the result: for A and B it is the univariate
ANOVA F of each feature across the seven classes, computed after standardising
each subject separately so that between-subject offsets -- which are large here,
about nine points -- cannot dominate. It says where class-related variance sits.
It is NOT the model's attribution: the model is multivariate and could use a
feature this statistic scores low. The accuracy claims come from the runs, not
from these maps.

    python scripts/plot_brain.py --cache ~/eeg/cov_200.npz \\
        --locs ~/eeg/MAET_official/EEG_feature_extractor/channel_62_pos.locs \\
        --results . --out-dir docs/paper/fig
"""
import argparse
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from seedvii.config import INV_EMOTION_MAP, N_CLASSES  # noqa: E402
from seedvii.montage import load_locs  # noqa: E402

COL_W = 3.45
PAGE_W = 7.16          # IEEE two-column text width, in inches
N_CHAN = 62
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
BAND_HZ = ("1–4 Hz", "4–8 Hz", "8–14 Hz", "14–31 Hz", "31–49 Hz")
#: One colour per band, ordered like the spectrum itself and kept distinguishable
#: in grayscale by their lightness as well as their hue.
BAND_COLOUR = ("#3B5BDB", "#0CA678", "#F59F00", "#F76707", "#C92A2A")
#: The channel groups the artifact ablation drops, outlined on every scalp.
GROUP_COLOUR = ("#7048E8", "#2F9E44")
#: What each group is suspected of carrying, for the legend.
GROUP_WHY = {"frontal": "eye blinks and movements",
             "temporal": "jaw and neck muscles"}
#: Landmarks, not a full montage. Twenty labels on a panel this size overlap
#: into illegibility; eight spread-out ones orient a reader and leave the
#: surface visible.
LANDMARKS = ("FPZ", "F7", "F8", "T7", "T8", "CZ", "PZ", "OZ")


def feature_index(n_ch=N_CHAN):
    """Where each tangent-vector entry came from.

    The vector is written band by band; inside a band the first ``n_ch`` entries
    are the diagonal and the rest are the upper triangle in ``np.triu_indices``
    order.  Getting this wrong would put the map on the wrong electrodes and
    nothing downstream would notice, so it is built once here and tested.
    """
    iu = np.triu_indices(n_ch, k=1)
    per_band = n_ch * (n_ch + 1) // 2
    pairs = []
    for b in range(len(BANDS)):
        pairs += [(b, c, c) for c in range(n_ch)]
        pairs += [(b, int(i), int(j)) for i, j in zip(*iu)]
    assert len(pairs) == len(BANDS) * per_band
    return pairs


def class_separation(x, y, subj):
    """Univariate ANOVA F per feature, after standardising within each subject."""
    x = np.asarray(x, dtype=np.float64)
    z = np.empty_like(x)
    for s in np.unique(subj):
        m = subj == s
        block = x[m]
        sd = block.std(axis=0)
        sd[sd < 1e-12] = 1.0
        z[m] = (block - block.mean(axis=0)) / sd
    grand = z.mean(axis=0)
    between = np.zeros(z.shape[1])
    within = np.zeros(z.shape[1])
    for c in np.unique(y):
        g = z[y == c]
        between += len(g) * (g.mean(axis=0) - grand) ** 2
        within += ((g - g.mean(axis=0)) ** 2).sum(axis=0)
    k, n = len(np.unique(y)), len(z)
    within[within < 1e-12] = 1e-12
    return (between / (k - 1)) / (within / (n - k))


def per_channel_by_band(score, pairs, n_ch=N_CHAN, off_diagonal_only=True):
    """``(n_bands, n_ch)`` -- the same fold, kept separate per band."""
    out = np.zeros((len(BANDS), n_ch))
    for v, (b, i, j) in zip(score, pairs):
        if i == j:
            if not off_diagonal_only:
                out[b, i] += v
            continue
        out[b, i] += v
        out[b, j] += v
    return out


def per_pair_by_band(score, pairs, n_ch=N_CHAN):
    """``(n_bands, n_ch, n_ch)`` pair scores, one matrix per band."""
    out = np.zeros((len(BANDS), n_ch, n_ch))
    for v, (b, i, j) in zip(score, pairs):
        if i != j:
            out[b, i, j] += v
            out[b, j, i] += v
    return out


def per_channel(score, pairs, n_ch=N_CHAN, off_diagonal_only=True):
    """Fold the per-feature score onto electrodes.

    ``off_diagonal_only`` is the honest default for this paper: the diagonal IS
    DE, so including it would draw a map of what the baseline already had.
    """
    out = np.zeros(n_ch)
    for v, (_, i, j) in zip(score, pairs):
        if i == j:
            if not off_diagonal_only:
                out[i] += v
            continue
        out[i] += v
        out[j] += v
    return out


def per_pair(score, pairs, n_ch=N_CHAN):
    """``(n_ch, n_ch)`` symmetric matrix of pair scores, summed over bands."""
    out = np.zeros((n_ch, n_ch))
    for v, (_, i, j) in zip(score, pairs):
        if i != j:
            out[i, j] += v
            out[j, i] += v
    return out


def disc(locs):
    """EEGLAB polar to the flat disc every scalp map is drawn on: nose up."""
    th = np.array([math.radians(e.theta) for e in locs])
    r = np.array([e.radius for e in locs]) / 0.5
    return np.stack([r * np.sin(th), r * np.cos(th)], axis=1)


def _head(ax, lw=0.9):
    ax.add_artist(__import__("matplotlib").patches.Circle(
        (0, 0), 1.0, fill=False, lw=lw, color="black", zorder=4))
    ax.plot([-0.12, 0, 0.12], [0.99, 1.14, 0.99], color="black", lw=lw, zorder=4)
    for side in (-1, 1):
        ax.plot([side * 1.0, side * 1.08, side * 1.0], [0.18, 0, -0.18],
                color="black", lw=lw, zorder=4)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def _surface(values, xy):
    """The interpolated scalp surface, and the grid it lives on."""
    from scipy.interpolate import griddata

    edge = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    ring = np.stack([np.cos(edge), np.sin(edge)], axis=1)
    d = np.linalg.norm(ring[:, None, :] - xy[None, :, :], axis=2)
    w = 1.0 / np.maximum(d, 1e-6) ** 2
    ring_v = (w * values).sum(axis=1) / w.sum(axis=1)
    pts = np.vstack([xy, ring])
    vals = np.concatenate([values, ring_v])
    g = np.linspace(-1, 1, 260)
    gx, gy = np.meshgrid(g, g)
    zi = griddata(pts, vals, (gx, gy), method="cubic")
    zi = np.clip(zi, float(np.min(values)), float(np.max(values)))
    zi[gx ** 2 + gy ** 2 > 1.0] = np.nan
    return gx, gy, zi


def _group_box(ax, xy, idx, colour, label=None):
    """A padded rectangle around one channel group's electrodes.

    The groups drawn are the ones the channel-drop ablation removes, so the box
    is not decoration: it names on the scalp what a row of that table takes
    away. Drawing it from the montage's own coordinates keeps the two in step.
    """
    from matplotlib.patches import Rectangle

    pad = 0.055
    for k, cluster in enumerate(_clusters(xy[idx])):
        pts = xy[idx][cluster]
        x0, y0 = pts[:, 0].min() - pad, pts[:, 1].min() - pad
        w = float(np.ptp(pts[:, 0])) + 2 * pad
        h = float(np.ptp(pts[:, 1])) + 2 * pad
        ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=colour,
                               lw=1.0, zorder=5, label=label if k == 0 else None))


def _clusters(pts, gap=0.5):
    """Split a group's electrodes into horizontally separate clusters.

    One rectangle around the temporal group -- FT7, T7, TP7 on the left and
    FT8, T8, TP8 on the right -- spans the whole head and encloses some thirty
    central electrodes the channel-drop ablation never removes, so the figure
    said a row of Table IV took away the central strip when it took away six
    lateral sites.  A gap in x wider than ``gap`` (head radius is 1 in disc
    coordinates) starts a new cluster; the frontal group is contiguous across
    the front and stays one box.
    """
    order = np.argsort(pts[:, 0])
    cuts = np.where(np.diff(pts[order, 0]) > gap)[0] + 1
    return np.split(order, cuts)


def figure_scalp_bands(by_band, locs, path, groups=("frontal", "temporal"),
                       annotate=True):
    """One scalp per band, on ONE shared diverging scale so they compare.

    Five panels answer a question one panel cannot: whether the coupling that
    separates emotions sits in the slow rhythms or the fast ones.  That matters
    here beyond curiosity -- muscle artifact is broadband and strongest in
    gamma, so a gain that lives only in the top band would need a different
    explanation than one spread across the spectrum.

    The scale is centred on the mean over all five bands, so warm means "this
    electrode's couplings separate the emotions better than the average
    electrode does" and cool means worse.  The quantity itself is non-negative;
    the two colours are a comparison with that mean, not a sign, and the
    colour-bar label says so rather than leaving a reader to assume otherwise.

    The boxes mark the two channel groups the artifact ablation drops -- the
    prefrontal and frontal electrodes where blinks and saccades dominate, and
    the lateral temporal ones where jaw and neck muscle does.  Putting them on
    the map is what makes that table legible: the figure raises the worry and
    the table settles it.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from seedvii.montage import CHANNEL_GROUPS, channel_indices

    xy = disc(locs)
    xy = xy * (0.93 / max(1e-9, np.abs(xy).max()))
    centre = float(np.mean(by_band))
    span = float(np.percentile(np.abs(by_band - centre), 95))
    levels = np.linspace(centre - span, centre + span, 17)

    boxes = [(g, channel_indices(locs, CHANNEL_GROUPS[g]), c)
             for g, c in zip(groups, GROUP_COLOUR)]

    fig, axes = plt.subplots(1, len(BANDS), figsize=(PAGE_W, PAGE_W / 4.15))
    for k, (ax, vals, name, hz, colour) in enumerate(
            zip(axes, by_band, BANDS, BAND_HZ, BAND_COLOUR)):
        gx, gy, zi = _surface(vals, xy)
        im = ax.contourf(gx, gy, zi, levels=levels, cmap="RdBu_r",
                         extend="both", zorder=1)
        ax.contour(gx, gy, zi, levels=levels[::2], colors="0.25",
                   linewidths=0.25, zorder=2)
        ax.scatter(xy[:, 0], xy[:, 1], s=3.2, facecolor="white",
                   edgecolor="0.2", linewidths=0.35, zorder=3)
        for _, idx, gcolour in boxes:
            _group_box(ax, xy, idx, gcolour)
        # Landmarks on the first panel only, and only eight of them: the first
        # version labelled every electrode in both boxes and they overlapped
        # into a smear.
        if annotate and k == 0:
            want = {l.upper() for l in LANDMARKS}
            for i, e in enumerate(locs):
                if e.label.upper() not in want:
                    continue
                ax.annotate(e.label, xy[i], fontsize=4.0, ha="center",
                            va="center", color="0.1", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.10", fc="white",
                                      ec="none", alpha=0.8))
        _head(ax, lw=0.8)
        ax.set_title(f"{name.capitalize()}\n{hz}", fontsize=7.5, color=colour,
                     pad=3)

    handles = [Line2D([], [], color=c, lw=1.1,
                      label=f"{g.capitalize()} sites ({GROUP_WHY.get(g, '')})".replace(" ()", ""))
               for g, _, c in boxes]
    axes[0].legend(handles=handles, fontsize=5.8, frameon=False,
                   loc="upper left", bbox_to_anchor=(-0.08, 0.02), ncol=1,
                   handlelength=1.2, handletextpad=0.4, labelspacing=0.35)
    cb = fig.colorbar(im, ax=axes, fraction=0.016, pad=0.012,
                      ticks=[levels[0], centre, levels[-1]])
    cb.ax.set_yticklabels(["below\naverage", "average", "above\naverage"],
                          fontsize=6)
    cb.set_label("how well a site separates emotions", fontsize=6.6)
    fig.savefig(path)
    plt.close(fig)


def figure_scalp(values, locs, path, label="class separation (a.u.)"):
    import matplotlib.pyplot as plt

    xy = disc(locs)
    # Keep the electrodes inside the drawn head, whatever the file's radii.
    xy = xy * (0.93 / max(1e-9, np.abs(xy).max()))
    gx, gy, zi = _surface(values, xy)

    # A few temporal sites sit far above the rest. Scaling colour to the full
    # range spends most of the map on one tail and leaves the scalp uniformly
    # pale; the 5th-95th percentile keeps the structure visible, and `extend`
    # marks that the extremes run past the bar rather than hiding them.
    lo_v, hi_v = np.percentile(values, [5, 95])
    levels = np.linspace(lo_v, hi_v, 16)

    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.92))
    im = ax.contourf(gx, gy, zi, levels=levels, cmap="YlOrRd", extend="both",
                     zorder=1)
    # Fewer lines than fills: one per two bands, or the map turns into hatching.
    ax.contour(gx, gy, zi, levels=levels[::2], colors="0.3", linewidths=0.3,
               zorder=2)
    ax.scatter(xy[:, 0], xy[:, 1], s=4, color="0.15", zorder=3)
    _head(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label(label, fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def figure_circle(by_band, locs, path, top=10):
    """The strongest pairs per band -- the part DE cannot express at all.

    Colour carries the band, so the reader sees not only WHICH electrodes couple
    but in which rhythm, which is the same question the band panels ask.
    """
    import matplotlib.pyplot as plt
    from matplotlib.path import Path
    from matplotlib.lines import Line2D
    import matplotlib.patches as mpatches

    by_band = np.asarray(by_band)
    if by_band.ndim == 2:                    # one matrix: treat as a single band
        by_band = by_band[None]
    n = len(locs)
    ang = np.linspace(90, -270, n, endpoint=False)
    xy = np.stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))], axis=1)
    iu = np.triu_indices(n, k=1)

    picks = []
    for b, mat in enumerate(by_band):
        vals = mat[iu]
        for k in np.argsort(vals)[::-1][:top]:
            picks.append((float(vals[k]), b, int(iu[0][k]), int(iu[1][k])))
    vmin = min(p[0] for p in picks)
    vmax = max(p[0] for p in picks)

    fig, ax = plt.subplots(figsize=(COL_W, COL_W))
    for v, b, i, j in sorted(picks):
        w = (v - vmin) / (vmax - vmin + 1e-12)
        verts = [tuple(xy[i]), (0, 0), tuple(xy[j])]
        ax.add_patch(mpatches.PathPatch(
            Path(verts, [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
            fill=False, lw=0.7 + 1.8 * w, alpha=0.45 + 0.55 * w,
            color=BAND_COLOUR[b % len(BAND_COLOUR)], zorder=2))
    ax.scatter(xy[:, 0], xy[:, 1], s=7, color="0.2", zorder=3)
    for k, e in enumerate(locs):
        a = ang[k]
        ax.text(1.07 * xy[k, 0], 1.07 * xy[k, 1], e.label, fontsize=5.0,
                ha="left" if -90 < a < 90 else "right", va="center",
                rotation=a if -90 < a < 90 else a + 180, rotation_mode="anchor")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.42, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    if len(by_band) > 1:
        ax.legend(handles=[Line2D([0], [0], color=c, lw=1.6, label=nm)
                           for c, nm in zip(BAND_COLOUR, BANDS)],
                  fontsize=5.6, frameon=False, ncol=5, loc="lower center",
                  handlelength=1.1, columnspacing=.9, handletextpad=.35,
                  bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def per_emotion(results_dir, cell="S3"):
    """Mean per-class accuracy over every row in a directory."""
    import glob
    import json
    acc = [[] for _ in range(N_CLASSES)]
    for path in glob.glob(os.path.join(results_dir, "*.jsonl")):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in r or r.get("cell") != cell or not r.get("per_class_acc"):
                    continue
                for c, v in enumerate(r["per_class_acc"]):
                    if v is not None and not math.isnan(v):
                        acc[c].append(100.0 * v)
    if not any(acc):
        raise SystemExit(f"{results_dir}: no per-class accuracies for {cell}")
    return [sum(a) / len(a) if a else float("nan") for a in acc]


def figure_emotions(de, cov, path):
    import matplotlib.pyplot as plt

    names = [INV_EMOTION_MAP[c] for c in range(N_CLASSES)]
    x = np.arange(N_CLASSES)
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.6))
    ax.bar(x - 0.2, de, width=0.4, label="DE", color="#A5C8E1",
           edgecolor="#22384A", linewidth=0.5)
    ax.bar(x + 0.2, cov, width=0.4, label="Covariance", color="#C92A2A",
           edgecolor="#5A1111", linewidth=0.5)
    for xi, (d, c) in enumerate(zip(de, cov)):
        ax.text(xi + 0.2, c + 1.2, f"+{c - d:.0f}", fontsize=5.6, ha="center",
                color="#5A1111")
    ax.axhline(100.0 / N_CLASSES, color="0.4", lw=0.8, ls=(0, (3, 2)))
    # Right end, inside a widened axis: at the left it sat on the first bar,
    # and hard against the right edge the axes box clipped it.
    ax.set_xlim(-0.75, N_CLASSES - 0.1)
    ax.text(N_CLASSES - 0.2, 100.0 / N_CLASSES + 1.5, "chance", fontsize=6.5,
            ha="right", va="bottom", color="0.3")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.5, rotation=20, ha="right")
    ax.set_ylabel("accuracy (%)", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    # Above the axes: inside, it landed on the tallest pair's gain label.
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower left",
              bbox_to_anchor=(0, 1.01), handlelength=1.2, columnspacing=1.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="cov_200.npz from screen_covariance")
    ap.add_argument("--locs", required=True, help="channel_62_pos.locs")
    ap.add_argument("--results", default=".", help="where results/ lives")
    ap.add_argument("--de-arm", default="results/base9")
    ap.add_argument("--cov-arm", default="results/cov9")
    ap.add_argument("--out-dir", default="docs/paper/fig")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png"])
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    # 300 dpi: a 3.45-inch column figure at the default 100 dpi is 345 pixels
    # wide, which is what makes a PNG preview look soft.
    # STIXGeneral ships with matplotlib, so the server, which has no Times New
    # Roman, sets the same Times-like text as the other figures.
    matplotlib.rcParams.update({"font.family": "serif",
                                "font.serif": ["Times New Roman", "STIXGeneral",
                                               "DejaVu Serif"],
                                "pdf.fonttype": 42,
                                "savefig.bbox": "tight", "savefig.dpi": 300,
                                "figure.dpi": 300})

    z = np.load(args.cache)
    T, y, subj = z["T"], z["y"], z["subj"]
    T = T.reshape(len(T), -1)
    pairs = feature_index()
    if T.shape[1] != len(pairs):
        raise SystemExit(f"{args.cache}: {T.shape[1]} features, expected {len(pairs)}")

    score = class_separation(T, y, subj)
    locs = load_locs(args.locs)
    os.makedirs(args.out_dir, exist_ok=True)

    f_a = os.path.join(args.out_dir, f"scalp.{args.format}")
    f_ab = os.path.join(args.out_dir, f"scalp-bands.{args.format}")
    f_b = os.path.join(args.out_dir, f"pairs.{args.format}")
    f_c = os.path.join(args.out_dir, f"per-emotion.{args.format}")

    figure_scalp(per_channel(score, pairs), locs, f_a)
    figure_scalp_bands(per_channel_by_band(score, pairs), locs, f_ab)
    mat = per_pair(score, pairs)
    figure_circle(per_pair_by_band(score, pairs), locs, f_b, top=args.top)
    de = per_emotion(os.path.join(args.results, args.de_arm))
    cov = per_emotion(os.path.join(args.results, args.cov_arm))
    figure_emotions(de, cov, f_c)

    print(f"wrote {f_a}\nwrote {f_ab}\nwrote {f_b}\nwrote {f_c}")
    band_ch = per_channel_by_band(score, pairs)
    print("  class separation summed per band:")
    for name, hz, v in zip(BANDS, BAND_HZ, band_ch.sum(axis=1)):
        print(f"    {name:6s} {hz:8s} {v:10.1f}")
    iu = np.triu_indices(N_CHAN, k=1)
    top = np.argsort(mat[iu])[::-1][:args.top]
    print(f"  strongest {args.top} pairs:")
    for k in top:
        i, j = int(iu[0][k]), int(iu[1][k])
        print(f"    {locs[i].label:>5s} - {locs[j].label:<5s} {mat[i, j]:.2f}")
    print("  accuracy per emotion (DE -> covariance):")
    for c in range(N_CLASSES):
        print(f"    {INV_EMOTION_MAP[c]:9s} {de[c]:5.1f} -> {cov[c]:5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
