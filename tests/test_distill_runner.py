"""The runner carries --distill / --distill-conf into job_id and TrainConfig."""
import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii import runner  # noqa: E402
from seedvii.runner import Job  # noqa: E402


def _job(**kw):
    return Job("S3", 0, 0, "maet", 9, "per_session", "eeg", **kw)


def test_the_teacher_and_the_weighting_are_part_of_the_job_id():
    plain, eye, self_, conf = (_job(), _job(distill="eye"), _job(distill="self"),
                               _job(distill="eye", distill_conf=True))
    assert "kd" not in plain.id("f0") and "|kc" not in plain.id("f0")
    assert eye.id("f0").endswith("|kdeye") and self_.id("f0").endswith("|kdself")
    assert conf.id("f0").endswith("|kdeye|kc")
    assert len({j.id("f0") for j in (plain, eye, self_, conf)}) == 4


def test_the_flags_reach_the_training_config():
    args = argparse.Namespace(max_epochs=7, schedule_epochs=None, patience=3,
                              select_metric="accuracy", data_dir="/nonexistent")
    cfg = runner.config_for_job(_job(distill="self", distill_conf=True), args, "cpu")
    assert (cfg.distill, cfg.distill_conf) == ("self", True)


def test_the_runner_refuses_a_distilled_multimodal_student(capsys):
    with pytest.raises(SystemExit):
        runner.main(["--data-dir", "/nonexistent", "--methods", "maet",
                     "--modality", "both", "--distill", "eye", "--dry-run"])
    assert "--modality eeg" in capsys.readouterr().err
