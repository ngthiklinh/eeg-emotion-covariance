"""SD-MAET, last round: the video branch as a detached probe, and prototypes alone.

The first SD-MAET run hurt every cell by ~4.5 pp with the gap unchanged. The
diagnosed cause: an 80-way video loss (ln 80 = 4.4 at start, over twice the
emotion loss) shared the trunk and pulled it toward recognising videos.

  detach  the video branch reads a detached feature -- it probes how much video
          identity the trunk carries without training the trunk to carry it;
          the orthogonality term then moves only the emotion branch.
  proto   no video branch at all: the cross-video prototype term alone.
"""
import argparse
import math
import os
import sys
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import seedvii.train as T  # noqa: E402
from seedvii.models import MAET  # noqa: E402
from seedvii.splits import build_folds  # noqa: E402

HP = {"embed_dim": 32, "lr": 3e-4, "weight_decay": 1e-4}
SD = T.TrainConfig(max_epochs=3, patience=3, warmup_epochs=0, device="cpu",
                   normalizer="per_session", stim_disentangle=True)


def _video_loss_grads(detach):
    torch.manual_seed(0)
    m = MAET(embed_dim=32)
    m.enable_stim_disentangle(5, detach=detach)
    m.train()
    m(eeg=torch.randn(8, 310))
    F.cross_entropy(m.head_clip(m.last_zs), torch.arange(8) % 5).backward()
    trunk = [p for n, p in m.named_parameters() if n.startswith(("blocks", "eeg_transform"))]
    reached = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trunk)
    return reached, m.proj_stim.weight.grad


def test_a_detached_video_branch_sends_no_gradient_into_the_trunk():
    reached, probe_grad = _video_loss_grads(detach=True)
    assert not reached
    assert probe_grad is not None and float(probe_grad.abs().sum()) > 0


def test_the_attached_branch_of_the_first_run_did_reach_the_trunk():
    """The control: this is the path the diagnosis blames."""
    reached, _ = _video_loss_grads(detach=False)
    assert reached


@pytest.fixture(scope="module")
def gpu(synthetic_ds):
    return T.GpuData(synthetic_ds, device="cpu")


@pytest.mark.parametrize("mode", ["detach", "proto"])
def test_the_final_round_modes_train_end_to_end(gpu, synthetic_ds, mode):
    fold = build_folds(synthetic_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = T.run_fold(gpu, fold, "maet", HP, 0, replace(SD, sd_mode=mode))
    assert row["sd_mode"] == mode and math.isfinite(row["accuracy"])
    if mode == "proto":
        assert row["clip_head_acc"] is None          # no video branch was trained
    else:
        assert 0.0 <= row["clip_head_acc"] <= 1.0


@pytest.mark.parametrize("kwargs,msg", [
    (dict(method="maet", modality="eeg", sd=False, sd_mode="detach"), "--stim-disentangle"),
    (dict(method="maet", modality="eeg", sd=True, sd_mode="half"), "choose from"),
])
def test_bad_modes_are_refused(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        T.check_sd(**kwargs)


def test_the_mode_is_part_of_the_job_id_and_reaches_the_config():
    from seedvii.runner import Job, config_for_job

    def job(**kw):
        return Job("S3", 0, 0, "maet", 9, "per_session", "eeg", stim_disentangle=True, **kw)

    assert job().id("f0").endswith("|sd")                      # the first run's ids stand
    assert job(sd_mode="detach").id("f0").endswith("|sddetach")
    assert job(sd_mode="proto").id("f0").endswith("|sdproto")
    args = argparse.Namespace(max_epochs=7, schedule_epochs=None, patience=3,
                              select_metric="accuracy", data_dir="/nonexistent")
    assert config_for_job(job(sd_mode="proto"), args, "cpu").sd_mode == "proto"
