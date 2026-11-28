"""read_arm must not average subjects over different configuration sets.

arm_key leaves the configuration out on purpose, so one directory can hold a
full 18-configuration sweep for some subjects and a one-configuration screen
for all of them -- which is exactly what results/sp_chan became. The per-subject
mean then covers 18 configurations for some subjects and one for others, and
comparing that against a screen-only arm mixes the arm with the grid.
"""
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

import read_arm as RA  # noqa: E402

CFGS = [f"d64_lr0.000{i}_wd0.01" for i in range(1, 4)]


def _write(d, plan, method="vaswani", suffix=""):
    """plan: {subject: {config: accuracy}}"""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.jsonl"), "a") as fh:
        for s, per in plan.items():
            for cfg, acc in per.items():
                fh.write(json.dumps({
                    "cell": "S3", "test_subject": s, "accuracy": acc,
                    "job_id": f"S3|0|S3_s{s:02d}_-|{method}|{cfg}|per_session|eeg{suffix}",
                }) + "\n")
    return str(d)


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["read_arm", *argv])
    return RA.main()


def test_a_directory_mixing_a_sweep_with_a_screen_is_refused(tmp_path, monkeypatch, capsys):
    # sp_chan's shape: every subject has CFGS[0]; the first 8 also have the others.
    chan = {s: {CFGS[0]: 0.30} for s in range(1, 21)}
    for s in range(1, 9):
        chan[s].update({CFGS[1]: 0.50, CFGS[2]: 0.50})
    a = _write(tmp_path / "chan", chan)
    b = _write(tmp_path / "band", {s: {CFGS[0]: 0.31} for s in range(1, 21)},
               suffix="|taband")
    assert _run(monkeypatch, a, b) == 1
    out = capsys.readouterr().out
    assert "UNEVEN CONFIGURATIONS" in out
    assert f"--hp {CFGS[0]}" in out


def test_the_hp_filter_makes_the_same_pair_readable(tmp_path, monkeypatch, capsys):
    chan = {s: {CFGS[0]: 0.30} for s in range(1, 21)}
    for s in range(1, 9):
        chan[s].update({CFGS[1]: 0.50, CFGS[2]: 0.50})
    a = _write(tmp_path / "chan", chan)
    b = _write(tmp_path / "band", {s: {CFGS[0]: 0.31} for s in range(1, 21)},
               suffix="|taband")
    assert _run(monkeypatch, a, b, "--hp", CFGS[0]) == 0
    out = capsys.readouterr().out
    assert "UNEVEN" not in out
    assert f"config {CFGS[0]}" in out
    # The screen config alone: 30.00 vs 31.00, not a mean dragged up by 50s.
    assert "30.00" in out and "31.00" in out


def test_a_full_grid_against_a_single_config_arm_is_refused(tmp_path, monkeypatch, capsys):
    a = _write(tmp_path / "grid", {s: {c: 0.30 for c in CFGS} for s in range(1, 21)})
    b = _write(tmp_path / "one", {s: {CFGS[0]: 0.31} for s in range(1, 21)},
               suffix="|taband")
    assert _run(monkeypatch, a, b) == 1
    assert "a grid mean against a different grid" in capsys.readouterr().out


def test_allow_uneven_reads_anyway(tmp_path, monkeypatch, capsys):
    a = _write(tmp_path / "grid", {s: {c: 0.30 for c in CFGS} for s in range(1, 21)})
    b = _write(tmp_path / "one", {s: {CFGS[0]: 0.31} for s in range(1, 21)},
               suffix="|taband")
    assert _run(monkeypatch, a, b, "--allow-uneven") == 0


def test_two_full_grids_are_read_as_before(tmp_path, monkeypatch, capsys):
    a = _write(tmp_path / "a", {s: {c: 0.30 for c in CFGS} for s in range(1, 21)})
    b = _write(tmp_path / "b", {s: {c: 0.32 for c in CFGS} for s in range(1, 21)},
               suffix="|taband")
    assert _run(monkeypatch, a, b) == 0
    assert "UNEVEN" not in capsys.readouterr().out


def test_an_hp_neither_arm_has_says_so(tmp_path, monkeypatch, capsys):
    a = _write(tmp_path / "a", {s: {CFGS[0]: 0.30} for s in range(1, 21)})
    b = _write(tmp_path / "b", {s: {CFGS[0]: 0.30} for s in range(1, 21)},
               suffix="|taband")
    assert _run(monkeypatch, a, b, "--hp", "d99_nope") == 1
    assert "--hp d99_nope" in capsys.readouterr().out


def test_coverage_problem_counts_the_odd_subjects():
    cov = {1: frozenset("a"), 2: frozenset("a"), 3: frozenset("ab")}
    msg = RA.coverage_problem(cov)
    assert msg.startswith("1 of 3")
    assert RA.coverage_problem({1: frozenset("a"), 2: frozenset("a")}) is None
