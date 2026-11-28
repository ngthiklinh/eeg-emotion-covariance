"""Fig. 1, the overview: what it must not get wrong.

The drawing is not pinned. The facts are: it draws no number (the author's
rule, 2026-11-25), the two input lanes line up step for step, the grids in
panel (b) are the very layouts of plot_protocol.py, and the gap bracket spans
exactly the two matched cells.
"""
import importlib.util
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def po():
    return _load("plot_overview")


def test_the_figure_draws_no_number(po):
    digits = [t for t in po.drawn_text() if re.search(r"\d", t)]
    assert not digits, f"Fig. 1 must carry no numbers: {digits}"


def test_the_two_lanes_line_up_step_for_step(po):
    assert len(po.LANE_DE) == len(po.LANE_COV) == 3


def test_the_shared_pipeline_is_the_papers(po):
    assert po.SHARED == ["LDS smoothing", "z-score per session", "MAET",
                         "inner-validation selection"]


def test_the_grids_are_the_protocol_layouts(po):
    pp = _load("plot_protocol")
    assert [name for _k, name, _t, _e in po.CELLS] == ["benchmark", "seen", "unseen"]
    roles = set()
    for name in ("benchmark", "seen", "unseen"):
        roles |= set(pp.layout(name).values())
    assert roles <= set(po.GRID_STYLE)


def test_the_gap_bracket_spans_the_matched_cells(po):
    assert po.GAP_BRACKET == ("s3p", "s4")


def test_it_writes_a_figure(po, tmp_path):
    pytest.importorskip("matplotlib")
    assert po.main(["--out-dir", str(tmp_path), "--format", "png"]) == 0
    assert (tmp_path / "overview.png").stat().st_size > 0
