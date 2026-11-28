"""--hp-grid restricts a read to one grid's configurations.

results/kd_eeg_grid now holds 36 configurations: the paper's 18, then the 18
appended by --hp-grid wide. Any claim made on the paper's own grid has to be
read from the first 18 alone, or the arm answers a different question than the
baseline it is compared with.
"""
import importlib.util
import json
import os

import pytest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sa():
    return _load("select_arm")


PAPER_CFG = "d64_lr3e-05_wd0.0001"        # paper grid, position 9
WIDE_CFG = "d128_lr0.001_wd0.1"           # appended by --hp-grid wide, position 35


def _write(d, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w0.jsonl"), "w") as fh:
        for cfg, val, acc in rows:
            for s in range(1, 21):
                hp = dict(zip(("embed_dim", "lr", "weight_decay"),
                              (128, 1e-3, 0.1) if cfg == WIDE_CFG else (64, 3e-5, 1e-4)))
                fh.write(json.dumps({
                    "cell": "S3", "modality": "eeg", "method": "maet",
                    "normalizer": "per_session", "accuracy": acc, "best_val": val,
                    "hp": hp,
                    "job_id": f"S3|0|s{s}|maet|{cfg}|per_session|eeg"}) + "\n")


def test_select_arm_on_the_paper_grid_ignores_the_appended_configs(sa, tmp_path):
    _write(tmp_path / "arm", [(PAPER_CFG, 0.43, 0.42), (WIDE_CFG, 0.45, 0.44)])
    arms, _, _ = sa.choose([str(tmp_path / "arm")], configs=sa.grid_configs("paper"))
    assert arms[0]["cfg"] == PAPER_CFG
    assert arms[0]["test"] == pytest.approx(42.0)


def test_select_arm_unfiltered_still_sees_every_config(sa, tmp_path):
    _write(tmp_path / "arm", [(PAPER_CFG, 0.43, 0.42), (WIDE_CFG, 0.45, 0.44)])
    arms, _, _ = sa.choose([str(tmp_path / "arm")])
    assert arms[0]["cfg"] == WIDE_CFG


def test_the_paper_grid_does_not_contain_the_appended_configs(sa):
    assert PAPER_CFG in sa.grid_configs("paper")
    assert WIDE_CFG not in sa.grid_configs("paper")
    assert WIDE_CFG in sa.grid_configs("wide")
