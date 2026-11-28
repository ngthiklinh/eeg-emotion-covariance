"""The scalp map must sit on the right electrodes.

The tangent vector is written band by band, diagonal first, then the upper
triangle. If that mapping is off by one the map is drawn on the wrong channels
and every downstream sentence about frontal or temporal sites is wrong, with
nothing to catch it -- the figure still looks like a scalp.
"""
import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "plot_brain.py")


@pytest.fixture(scope="module")
def pb():
    spec = importlib.util.spec_from_file_location("plot_brain", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_index_matches_the_vector_the_extractor_writes(pb):
    pairs = pb.feature_index(n_ch=6)
    assert len(pairs) == 5 * (6 * 7 // 2)
    # First band: six diagonal entries, then the upper triangle in order.
    assert pairs[:6] == [(0, c, c) for c in range(6)]
    assert pairs[6] == (0, 0, 1) and pairs[7] == (0, 0, 2)
    # Second band starts over at its own offset.
    assert pairs[21] == (1, 0, 0)


def test_one_loud_pair_lands_on_its_two_electrodes(pb):
    pairs = pb.feature_index(n_ch=6)
    score = np.zeros(len(pairs))
    score[pairs.index((0, 1, 4))] = 10.0
    per_ch = pb.per_channel(score, pairs, n_ch=6)
    assert per_ch[1] == 10.0 and per_ch[4] == 10.0
    assert per_ch[[0, 2, 3, 5]].sum() == 0.0
    mat = pb.per_pair(score, pairs, n_ch=6)
    assert mat[1, 4] == 10.0 and mat[4, 1] == 10.0


def test_the_diagonal_is_left_out_because_it_is_de(pb):
    pairs = pb.feature_index(n_ch=6)
    score = np.zeros(len(pairs))
    score[pairs.index((0, 3, 3))] = 7.0          # a diagonal entry = DE
    assert pb.per_channel(score, pairs, n_ch=6).sum() == 0.0
    assert pb.per_channel(score, pairs, n_ch=6,
                          off_diagonal_only=False)[3] == 7.0


def test_class_separation_finds_the_feature_that_moves_with_the_label(pb):
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(7), 40)
    subj = np.repeat(np.arange(4), 70)
    x = rng.standard_normal((len(y), 5))
    x[:, 2] += y * 1.5                            # the only informative column
    f = pb.class_separation(x, y, subj)
    assert int(np.argmax(f)) == 2
    assert f[2] > 10 * np.median(np.delete(f, 2))


def test_a_subject_offset_alone_does_not_score(pb):
    """Between-subject spread is ~9 points here; it must not drive the map."""
    rng = np.random.default_rng(1)
    y = np.tile(np.arange(7), 40)
    subj = np.repeat(np.arange(4), 70)
    x = rng.standard_normal((len(y), 3))
    x[:, 0] += subj * 20.0                        # huge, but unrelated to class
    f = pb.class_separation(x, y, subj)
    assert f[0] < 5.0


def _grid_locs(tmp_path):
    """A 62-channel montage laid out from the standard grid, for drawing tests."""
    import math

    from seedvii.montage import SEED_GRID, load_locs
    rows = len(SEED_GRID)
    cols = max(len(r) for r in SEED_GRID)
    lines, n = [], 0
    for r, row in enumerate(SEED_GRID):
        for c, lab in enumerate(row):
            if not lab:
                continue
            n += 1
            y = 1.0 - 2.0 * r / (rows - 1)
            x = 2.0 * c / (cols - 1) - 1.0
            lines.append(f"{n}\t{math.degrees(math.atan2(x, y)):.2f}\t"
                         f"{min(0.5, 0.5 * math.hypot(x, y) / 1.15):.5f}\t{lab}")
    p = tmp_path / "m.locs"
    p.write_text("\n".join(lines) + "\n")
    return load_locs(str(p))


def test_the_group_box_contains_every_channel_of_its_group(pb, tmp_path):
    """The boxes name, on the scalp, exactly what a row of the artifact table
    takes away. A box that missed an electrode would show the reader a
    different ablation from the one that ran."""
    import numpy as np

    from seedvii.montage import CHANNEL_GROUPS, channel_indices
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    locs = _grid_locs(tmp_path)
    xy = pb.disc(locs)
    fig, ax = plt.subplots()
    expected_boxes = {"frontal": 1, "temporal": 2}   # temporal is one per side
    for group in ("frontal", "temporal"):
        idx = channel_indices(locs, CHANNEL_GROUPS[group])
        before = len(ax.patches)
        pb._group_box(ax, xy, idx, "black")
        boxes = ax.patches[before:]
        assert len(boxes) == expected_boxes[group], group

        def inside(i, b):
            x0, y0 = b.get_xy()
            return (x0 <= xy[i, 0] <= x0 + b.get_width()
                    and y0 <= xy[i, 1] <= y0 + b.get_height())

        for i in idx:
            assert any(inside(i, b) for b in boxes), (group, locs[i].label)
        # And nothing the ablation keeps is drawn as if it were removed.
        kept = [i for i in range(len(locs)) if i not in set(idx)]
        if group == "temporal":
            assert not any(inside(i, b) for i in kept for b in boxes)
    plt.close(fig)


def test_the_band_panel_renders_with_its_boxes(pb, tmp_path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")

    locs = _grid_locs(tmp_path)
    rng = np.random.default_rng(0)
    by_band = 1.0 + 0.3 * rng.standard_normal((5, 62))
    out = tmp_path / "bands.pdf"
    pb.figure_scalp_bands(by_band, locs, str(out))
    assert out.stat().st_size > 2000


def test_every_landmark_exists_in_the_montage(tmp_path):
    """A landmark label that the montage lacks would silently go undrawn."""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("plot_brain", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "scripts", "plot_brain.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    have = {e.label.upper() for e in _grid_locs(tmp_path)}
    assert set(mod.LANDMARKS) <= have


def test_a_group_on_both_sides_of_the_head_gets_one_box_per_side(pb):
    """The temporal group is three electrodes on each side.  One rectangle around
    all six enclosed the central strip, which Table IV never removes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xy = np.array([[-0.97, 0.30], [-1.00, 0.00], [-0.97, -0.30],   # FT7 T7 TP7
                   [0.97, 0.30], [1.00, 0.00], [0.97, -0.30],      # FT8 T8 TP8
                   [0.00, 0.00]])                                  # CZ
    fig, ax = plt.subplots()
    pb._group_box(ax, xy, list(range(6)), "green", label="temporal")
    boxes = ax.patches
    assert len(boxes) == 2
    for r in boxes:
        x0, y0 = r.get_xy()
        assert not (x0 <= 0.0 <= x0 + r.get_width()), "a box encloses CZ"
    # The legend names the group once, not once per side.
    assert [r.get_label() for r in boxes].count("temporal") == 1
    plt.close(fig)


def test_a_contiguous_group_stays_one_box(pb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xy = np.array([[x, 0.7] for x in np.linspace(-0.8, 0.8, 9)])   # F7 .. F8
    fig, ax = plt.subplots()
    pb._group_box(ax, xy, list(range(9)), "purple")
    assert len(ax.patches) == 1
    plt.close(fig)
