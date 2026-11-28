"""The protocol figure: the three cells drawn as who trained on what.

The figure exists because the paper's newest claim -- that a cross-subject
split holds out the viewer while the film stays in training through everyone
else -- was carried only by prose. Its correctness is the layout, not the
drawing, so that is what is pinned here.
"""
import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "plot_protocol.py")


@pytest.fixture(scope="module")
def pp():
    spec = importlib.util.spec_from_file_location("plot_protocol", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_benchmark_scores_every_clip(pp):
    grid = pp.layout("benchmark")
    bottom = [grid[(pp.N_ROWS - 1, c)] for c in range(pp.N_CLIPS)]
    assert set(bottom) == {pp.TEST}
    assert pp.HIDDEN not in grid.values()


def test_the_two_matched_cells_share_their_training_block(pp):
    """The whole claim: same model, same training data, different scored clip.
    If these blocks ever differ the figure is drawing a different experiment
    from the one the paper ran."""
    seen, unseen = pp.layout("seen"), pp.layout("unseen")
    top = [(r, c) for r in range(pp.N_ROWS - 1) for c in range(pp.N_CLIPS)]
    assert {k: seen[k] for k in top} == {k: unseen[k] for k in top}


def test_the_withheld_clip_is_withheld_from_everyone(pp):
    for cell in ("seen", "unseen"):
        grid = pp.layout(cell)
        assert all(grid[(r, pp.HELD)] == pp.HIDDEN for r in range(pp.N_ROWS - 1))


def test_the_seen_cell_scores_a_clip_that_is_in_training(pp):
    grid = pp.layout("seen")
    assert grid[(pp.N_ROWS - 1, pp.SEEN)] == pp.TEST
    assert all(grid[(r, pp.SEEN)] == pp.TRAIN for r in range(pp.N_ROWS - 1))


def test_the_unseen_cell_scores_the_clip_nobody_trained_on(pp):
    grid = pp.layout("unseen")
    assert grid[(pp.N_ROWS - 1, pp.HELD)] == pp.TEST
    assert all(grid[(r, pp.HELD)] == pp.HIDDEN for r in range(pp.N_ROWS - 1))


def test_both_matched_cells_score_exactly_one_clip(pp):
    """Matched test-set size is why the seen cell exists at all: 7 clips against
    73 would differ in test-set variance as well as in stimulus overlap."""
    for cell in ("seen", "unseen"):
        bottom = [pp.layout(cell)[(pp.N_ROWS - 1, c)] for c in range(pp.N_CLIPS)]
        assert bottom.count(pp.TEST) == 1


def test_the_held_out_subject_never_appears_in_training(pp):
    for cell in ("benchmark", "seen", "unseen"):
        bottom = [pp.layout(cell)[(pp.N_ROWS - 1, c)] for c in range(pp.N_CLIPS)]
        assert pp.TRAIN not in bottom


def test_the_figure_is_written(pp, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    out = tmp_path / "protocol.pdf"
    pp.figure(str(out))
    assert out.stat().st_size > 1000
