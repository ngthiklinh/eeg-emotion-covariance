"""The wider hyper-parameter grid is appended, never inserted.

Job ids carry hp_key(grid[hp_pos]), so inserting a configuration would silently
rename every later position and orphan the rows already on disk.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii.config import HP_GRIDS, hp_grid, hp_key  # noqa: E402
from seedvii.runner import Job  # noqa: E402


def test_the_paper_grid_is_the_first_18_of_the_wide_one():
    paper, wide = hp_grid("paper"), hp_grid("wide")
    assert len(paper) == 18
    assert wide[:18] == paper


def test_the_wide_grid_adds_a_width_and_a_rate_without_duplicates():
    wide = hp_grid("wide")
    assert len(wide) == 36
    assert {hp["embed_dim"] for hp in wide} == {32, 64, 128}
    assert 1e-3 in {hp["lr"] for hp in wide}
    assert len({hp_key(hp) for hp in wide}) == len(wide)


def test_an_unknown_grid_is_refused():
    with pytest.raises(ValueError, match="unknown hp grid"):
        hp_grid("huge")
    assert HP_GRIDS == ("paper", "wide")


def test_a_shared_position_keeps_its_id_under_either_grid():
    kw = dict(cell="S3", seed=0, fold_pos=0, method="maet", hp_pos=9,
              normalizer="per_session", modality="eeg")
    assert Job(**kw).id("f0") == Job(**kw, hp_grid_name="wide").id("f0")


def test_a_wide_only_position_resolves_to_a_wide_configuration():
    j = Job("S3", 0, 0, "maet", 20, "per_session", "eeg", hp_grid_name="wide")
    assert hp_key(hp_grid("wide")[20]) in j.id("f0")


def test_the_runner_refuses_a_position_outside_the_chosen_grid(capsys):
    from seedvii import runner

    with pytest.raises(SystemExit):
        runner.main(["--data-dir", "/nonexistent", "--methods", "maet",
                     "--hp-positions", "20", "--dry-run"])
    assert "the grid has 18" in capsys.readouterr().err


def test_select_arm_pairs_over_subjects_not_folds(tmp_path):
    """A fold in the matched cells is a (round, subject) pair, so keying on the
    fold gave 240 units for 20 people and an interval narrower than the data
    supports. Twelve rounds of one subject are not twelve independent
    observations."""
    import importlib.util
    import json
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "select_arm", os.path.join(here, "scripts", "select_arm.py"))
    sa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sa)

    rows = []
    for subject in range(1, 21):
        for rnd in range(12):
            rows.append({
                "cell": "S4", "test_subject": subject, "best_val": 0.4,
                "accuracy": 0.30 + 0.001 * subject,
                "job_id": f"S4|0|r{rnd}s{subject}|maet|cfgA|per_session|eeg"})
    d = tmp_path / "arm"
    d.mkdir()
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    got = sa.summarise(sa.load(str(d), "S4"))
    assert got is not None
    _, _, _, per = got
    assert len(per) == 20, f"paired over {len(per)} units, expected 20 subjects"
    assert set(per) == set(range(1, 21))
