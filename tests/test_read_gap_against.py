"""read_gap --against: is one arm's seen-minus-unseen gap narrower than another's?

Each arm's gap is per subject; the comparison is paired over subjects on the
rounds complete in BOTH directories, so a partial run never biases one side.
"""
import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "read_gap.py")


@pytest.fixture(scope="module")
def rg():
    spec = importlib.util.spec_from_file_location("read_gap", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d, s3p, s4, rounds=(0, 1), jitter=0.0):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w0.jsonl"), "w") as fh:
        for s in range(1, 21):
            for r in rounds:
                for cell, acc in (("S3p", s3p), ("S4", s4 + jitter * (s % 3))):
                    fh.write(json.dumps(dict(
                        cell=cell, method="maet", normalizer="per_session",
                        modality="eeg", eye_dims="all", maet_semantics="paper",
                        test_subject=s, round=r, accuracy=acc + 0.001 * s,
                        best_val=0.5,
                        hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4}))
                        + "\n")


def test_a_narrower_gap_reads_as_negative(rg, tmp_path, capsys):
    _write(tmp_path / "base", 0.44, 0.32)                 # gap 12 pp
    _write(tmp_path / "arm", 0.43, 0.35, jitter=0.002)    # gap ~8 pp
    res = rg.compare(str(tmp_path / "arm"), str(tmp_path / "base"))
    assert res["diff"] == pytest.approx(-4.0, abs=0.3)
    assert res["n"] == 20
    assert "narrower" in capsys.readouterr().out


def test_only_rounds_complete_in_both_directories_are_used(rg, tmp_path):
    _write(tmp_path / "base", 0.44, 0.32, rounds=(0, 1, 2))
    _write(tmp_path / "arm", 0.43, 0.35, rounds=(0, 1), jitter=0.002)
    assert rg.compare(str(tmp_path / "arm"), str(tmp_path / "base"))["rounds"] == [0, 1]
