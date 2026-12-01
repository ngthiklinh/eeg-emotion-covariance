"""Fig. 3, three panels: the numbers it draws are the numbers of Table I."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMPS = os.path.join(ROOT, "docs", "port", "out")


@pytest.fixture(scope="module")
def pg():
    spec = importlib.util.spec_from_file_location(
        "plot_gap3", os.path.join(ROOT, "scripts", "plot_gap3.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def summaries(pg):
    if not all(os.path.exists(os.path.join(DUMPS, f"gap_{k}.json"))
               for k, *_ in pg.DATASETS):
        pytest.skip("per-subject dumps not present")
    return pg.load_all(DUMPS)


#: Table I of main.tex: (seen, unseen, gap, retention) per representation.
TABLE_I = {
    "seedvii":  {"de": (43.71, 32.91, 10.80, 60.66), "cov": (57.69, 44.33, 13.36, 68.06)},
    "faced":    {"de": (39.57, 16.91, 22.66, 17.10), "cov": (44.36, 18.46, 25.90, 20.52)},
    "emoeegmc": {"de": (18.07, 15.79, 2.28, 40.94), "cov": (22.18, 18.39, 3.79, 52.20)},
}


def test_summaries_reproduce_table_one(summaries):
    for key, reps in TABLE_I.items():
        for rep, (seen, unseen, gap, rho) in reps.items():
            g = summaries[key][rep]
            assert round(g["seen"], 2) == seen
            assert round(g["unseen"], 2) == unseen
            assert abs(g["gap"] - gap) < 0.006
            assert round(g["rho"], 2) == rho


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "docs", "paper", "main.tex")),
                    reason="the manuscript is not part of this repository")
def test_every_table_number_is_in_the_paper():
    tex = open(os.path.join(ROOT, "docs", "paper", "main.tex")).read()
    for reps in TABLE_I.values():
        for vals in reps.values():
            for v in vals:
                assert f"{v:.2f}" in tex


def test_dropped_counts_match_the_paper(summaries):
    assert summaries["emoeegmc"]["de"]["dropped"] == 20
    assert summaries["emoeegmc"]["cov"]["dropped"] == 12
    assert summaries["faced"]["cov"]["dropped"] == 1


def test_retention_drawn_only_where_readable(pg, summaries):
    text = " ".join(pg.drawn_text(summaries))
    assert "retains 68.1%" in text and "retains 20.5%" in text
    assert "retains 52.2%" not in text and "retention not readable" in text


def test_it_writes_a_figure(pg, summaries, tmp_path):
    pytest.importorskip("matplotlib")
    assert pg.main(["--out-dir", str(tmp_path), "--format", "png"]) == 0
    assert (tmp_path / "stimulus-gap.png").stat().st_size > 0
