"""Fig. 5, the channel-drop ablation on the scalp: its numbers are Table IV's.

The figure writes its numbers by hand, so what keeps it honest is that every
one of them appears in main.tex, that each row's electrode count is what is
left after removing its groups, and that each gain matches its two accuracies.
"""
import importlib.util
import math
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pc():
    return _load("plot_channel_drop")


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "docs", "paper", "main.tex")),
                    reason="the manuscript is not part of this repository")
def test_every_number_drawn_is_in_the_paper(pc):
    tex = open(os.path.join(ROOT, "docs", "paper", "main.tex")).read()
    missing = [n for n in pc.drawn_numbers() if n not in tex]
    assert not missing, f"numbers in Fig. 5 that main.tex never states: {missing}"


def test_electrode_counts_follow_from_the_groups(pc):
    from seedvii.montage import CHANNEL_GROUPS
    for drop, title, n, *_ in pc.ROWS:
        removed = sum(len(CHANNEL_GROUPS[g]) for g in drop)
        assert n == 62 - removed, title


def test_each_gain_matches_its_two_accuracies(pc):
    for _, title, _, de, cov, gain in pc.ROWS:
        assert abs((cov - de) - gain) <= 0.02, title


def test_the_figure_is_written(pc, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from seedvii.montage import SEED_GRID, load_locs
    rows, cols = len(SEED_GRID), max(len(r) for r in SEED_GRID)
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
    out = tmp_path / "channel-drop.pdf"
    pc.figure(load_locs(str(p)), str(out))
    assert out.stat().st_size > 1000
