"""Selection across arms must follow validation, never test.

The whole point of the script: when several variants are tried to raise the
number, taking the one with the best TEST accuracy reports the luckiest draw.
These tests plant an arm that wins on test but loses on validation and check
it is flagged, not chosen.
"""
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

import read as S  # noqa: E402


def _write(d, configs, seeds=(0,), n_sub=20, cell="S3"):
    """configs: {cfg: (best_val, accuracy)} -- same for every subject."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.jsonl"), "w") as fh:
        for cfg, (val, acc) in configs.items():
            for seed in seeds:
                for s in range(1, n_sub + 1):
                    fh.write(json.dumps({
                        "cell": cell,
                        "job_id": f"{cell}|{seed}|{cell}_s{s:02d}_-|maet|{cfg}|per_session|eeg",
                        "best_val": val, "accuracy": acc}) + "\n")
    return str(d)


def test_the_arm_is_chosen_by_validation_not_by_test(tmp_path):
    base = _write(tmp_path / "base", {"c": (0.30, 0.40)})
    good = _write(tmp_path / "good", {"c": (0.35, 0.42)})
    lucky = _write(tmp_path / "lucky", {"c": (0.25, 0.45)})   # best test, worst val
    arms, by_val, by_test = S.choose([base, good, lucky])
    assert by_val["name"] == "good"
    assert by_test["name"] == "lucky"


def test_the_test_winner_is_flagged_not_reported(tmp_path, capsys):
    base = _write(tmp_path / "base", {"c": (0.30, 0.40)})
    good = _write(tmp_path / "good", {"c": (0.35, 0.42)})
    lucky = _write(tmp_path / "lucky", {"c": (0.25, 0.45)})
    S.sel_main([base, good, lucky])
    out = capsys.readouterr().out
    assert "CHON theo kiem dinh trong" in out.split("good")[1].split("\n")[0]
    assert "KHONG dung de chon" in out
    assert "CANH BAO" in out


def test_within_an_arm_the_config_is_chosen_by_validation(tmp_path):
    d = _write(tmp_path / "a", {"cfgA": (0.40, 0.30), "cfgB": (0.30, 0.50)})
    val, cfg, test, per = S.summarise(S.sel_load(d, "S3"))
    assert cfg == "cfgA"
    assert test == pytest.approx(30.0)


def test_seeds_are_averaged_within_a_subject(tmp_path):
    d = tmp_path / "a"
    os.makedirs(d)
    with open(d / "w.jsonl", "w") as fh:
        for seed, acc in ((0, 0.30), (1, 0.50)):
            fh.write(json.dumps({"cell": "S3", "job_id": f"S3|{seed}|S3_s01_-|maet|c|x|eeg",
                                 "best_val": 0.3, "accuracy": acc}) + "\n")
    _, _, test, per = S.summarise(S.sel_load(str(d), "S3"))
    assert per == {"S3_s01_-": pytest.approx(40.0)}


def test_an_arm_without_validation_scores_cannot_be_chosen(tmp_path):
    base = _write(tmp_path / "base", {"c": (0.30, 0.40)})
    final = _write(tmp_path / "final", {"c": (float("nan"), 0.60)})
    arms, by_val, _ = S.choose([base, final])
    assert by_val["name"] == "base"
    assert not [a for a in arms if a["name"] == "final"][0]["usable"]


def test_an_incomplete_arm_is_excluded(tmp_path):
    base = _write(tmp_path / "base", {"c": (0.30, 0.40)})
    half = _write(tmp_path / "half", {"c": (0.99, 0.99)}, n_sub=10)
    arms, by_val, _ = S.choose([base, half])
    assert by_val["name"] == "base"


def test_when_validation_picks_the_baseline_nothing_is_claimed(tmp_path, capsys):
    base = _write(tmp_path / "base", {"c": (0.40, 0.40)})
    other = _write(tmp_path / "other", {"c": (0.30, 0.55)})
    S.sel_main([base, other])
    assert "no variant beats base" in capsys.readouterr().out
