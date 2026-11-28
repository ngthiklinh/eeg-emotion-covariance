"""The figures and the sentences must come from one pass over the results.

The draft once carried S3'/S4 means from one reader and their paired differences
from another, and the two disagreed in the second decimal. Everything the
figures draw is computed here, once, and dumped alongside them.
"""
import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "plot_paper.py")


@pytest.fixture(scope="module")
def pp():
    spec = importlib.util.spec_from_file_location("plot_paper", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d, cell, acc_by_subject):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w0.jsonl"), "w") as fh:
        for s, acc in acc_by_subject.items():
            fh.write(json.dumps({
                "cell": cell, "modality": "eeg", "method": "maet",
                "normalizer": "per_session", "accuracy": acc, "test_subject": s,
                "seed": 0,
                "job_id": f"{cell}|0|s{s}|maet|cfgA|per_session|eeg"}) + "\n")


def _pair(tmp, cell="S3", lift=0.10):
    base = {s: 0.40 + 0.002 * s for s in range(1, 21)}
    armv = {s: v + lift for s, v in base.items()}
    _write(os.path.join(tmp, "results", "b"), cell, base)
    _write(os.path.join(tmp, "results", "a"), cell, armv)
    return base, armv


def test_the_paired_read_matches_the_per_subject_values(pp, tmp_path):
    base, armv = _pair(str(tmp_path))
    r = pp.paired("results/b", "results/a", "S3", root=str(tmp_path))
    assert r["n"] == 20 and r["up"] == 20
    assert r["base"] == pytest.approx(100 * sum(base.values()) / 20)
    assert r["arm"] == pytest.approx(100 * sum(armv.values()) / 20)
    # The difference the figure draws is the difference the table prints.
    assert r["diff"] == pytest.approx(r["arm"] - r["base"], abs=1e-6)


def test_both_figures_are_written(pp, tmp_path):
    pytest.importorskip("matplotlib")
    _pair(str(tmp_path))
    row = pp.paired("results/b", "results/a", "S3", root=str(tmp_path))
    out = tmp_path / "fig"
    out.mkdir()
    pp.figure_one(row, str(out / "one.pdf"))
    pp.figure_two(pp.stimulus_gap(row, row), str(out / "two.pdf"))
    assert (out / "one.pdf").stat().st_size > 1000
    assert (out / "two.pdf").stat().st_size > 1000


def test_the_stimulus_gap_is_drawn_from_the_per_subject_values(pp):
    """Fig. 3 writes the gap in points and the retention the text quotes, so
    both must come from the same per-subject values, retention per subject
    first and averaged after, with a subject at chance dropped and counted."""
    chance = 100.0 / 7.0
    seen = {"subjects": ["1", "2", "3"], "base_by_subject": [40.0, 50.0, chance],
            "arm_by_subject": [60.0, 70.0, 30.0]}
    unseen = {"subjects": ["1", "2", "3"], "base_by_subject": [30.0, 35.0, 10.0],
              "arm_by_subject": [50.0, 52.0, 20.0]}
    g = pp.stimulus_gap(seen, unseen)
    assert g["base"]["gap"] == pytest.approx((10 + 15 + chance - 10) / 3)
    assert g["arm"]["seen"] == pytest.approx(160 / 3)
    want = [(30 - chance) / (40 - chance), (35 - chance) / (50 - chance)]
    assert g["base"]["rho"] == pytest.approx(100 * sum(want) / 2)
    assert g["base"]["dropped"] == 1 and g["arm"]["dropped"] == 0


def test_a_directory_with_no_rows_for_the_cell_is_refused(pp, tmp_path):
    _pair(str(tmp_path))
    with pytest.raises(SystemExit):
        pp.paired("results/b", "results/a", "S4", root=str(tmp_path))


def _write_seeds(d, cell, acc_by_subject, seeds, drift=0.0):
    """The same subjects across several draws; later draws can drift, so a read
    that quietly averages more of them lands somewhere else."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.jsonl"), "w") as fh:
        for s, acc in acc_by_subject.items():
            for i, seed in enumerate(seeds):
                fh.write(json.dumps({
                    "cell": cell, "modality": "eeg", "method": "maet",
                    "normalizer": "per_session", "accuracy": acc + drift * i,
                    "test_subject": s, "seed": seed,
                    "job_id": f"{cell}|{seed}|s{s}|maet|cfgA|per_session|eeg"}) + "\n")


def test_the_two_sides_are_read_over_the_seeds_they_share(pp, tmp_path):
    """base9 carries six draws from the distillation round and the arms compared
    against it carry three. Averaging each over whatever it holds puts a quieter
    estimate on one side of a paired difference than the other, and the figure
    would not show it."""
    base = {s: 0.40 + 0.002 * s for s in range(1, 21)}
    armv = {s: v + 0.10 for s, v in base.items()}
    _write_seeds(os.path.join(str(tmp_path), "results", "b"), "S3", base,
                 seeds=(0, 1, 2, 3, 4, 5), drift=0.02)
    _write_seeds(os.path.join(str(tmp_path), "results", "a"), "S3", armv,
                 seeds=(0, 1, 2), drift=0.02)
    r = pp.paired("results/b", "results/a", "S3", root=str(tmp_path))
    assert r["seeds"] == "0,1,2"
    # seeds 0,1,2 on both sides: the baseline mean is the first three draws,
    # not the six it happens to hold (which would sit 3 points higher).
    expected = 100 * (sum(base.values()) / 20 + 0.02)
    assert r["base"] == pytest.approx(expected, abs=1e-6)
    assert r["diff"] == pytest.approx(10.0, abs=1e-6)


def test_arms_sharing_no_seed_are_refused(pp, tmp_path):
    base = {s: 0.40 for s in range(1, 21)}
    _write_seeds(os.path.join(str(tmp_path), "results", "b"), "S3", base, seeds=(0,))
    _write_seeds(os.path.join(str(tmp_path), "results", "a"), "S3", base, seeds=(7,))
    with pytest.raises(SystemExit):
        pp.paired("results/b", "results/a", "S3", root=str(tmp_path))


def test_each_directory_is_read_once_per_cell(pp, tmp_path, monkeypatch):
    """Figure 2's first three rows are Figure 1's three cells.

    Without the cache the largest result directories were parsed four times in
    one run, and a run that silent for that long was interrupted as hung.
    """
    _pair(str(tmp_path))
    calls = []
    real = pp.load

    def counting(path, cell, *a, **k):
        calls.append((path, cell))
        return real(path, cell, *a, **k)

    monkeypatch.setattr(pp, "load", counting)
    pp.arm.cache_clear()
    for _ in range(3):
        pp.paired("results/b", "results/a", "S3", root=str(tmp_path))
    assert sorted(calls) == sorted({(os.path.join(str(tmp_path), d), "S3")
                                    for d in ("results/b", "results/a")})


def test_progress_goes_to_stderr_not_stdout(pp, tmp_path, capsys):
    """--json is parsed downstream; a progress line on stdout would break it."""
    _pair(str(tmp_path))
    pp.arm.cache_clear()
    pp.paired("results/b", "results/a", "S3", root=str(tmp_path))
    out, err = capsys.readouterr()
    assert out == ""
    assert "reading results/b [S3]" in err
