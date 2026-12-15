"""SD-MAET: a training-time video branch keeps video identity out of the emotion branch.

The output is only ever the emotion. The video branch exists during training to
hold "which video is this", and a cross-correlation penalty keeps that out of the
emotion branch; the emotion branch is also pulled toward each emotion as it shows
in OTHER videos. At test only z_e -> head_eeg runs.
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
CFG = T.TrainConfig(max_epochs=3, patience=3, warmup_epochs=0, device="cpu",
                    normalizer="per_session")
SD = replace(CFG, stim_disentangle=True)


# --------------------------------------------------------------------------- #
#  Pure pieces
# --------------------------------------------------------------------------- #

def test_clip_prototypes_are_per_clip_means():
    z = torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]])
    P = T.clip_prototypes(z, torch.tensor([0, 0, 1]), 2)
    assert torch.allclose(P, torch.tensor([[2.0, 0.0], [0.0, 2.0]]))


def test_each_video_casts_one_vote_in_its_emotion():
    """A long clip contributes one clip prototype, not one vote per window."""
    P = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    Q = T.emotion_prototypes(P, torch.tensor([0, 0, 1]), 2)
    assert torch.allclose(Q[0], F.normalize(torch.tensor([0.5, 0.5]), dim=0))


def _two_emotions():
    P = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]), dim=1)
    return P, torch.tensor([0, 0, 1, 1])


def test_prototype_loss_matches_a_hand_computation():
    P, clip_label = _two_emotions()
    z, idx, y = P[0:1].clone(), torch.tensor([0]), torch.tensor([0])
    Q = F.normalize(torch.stack([P[:2].mean(0), P[2:].mean(0)]), dim=1)
    expect = F.cross_entropy((F.normalize(z, dim=1) @ Q.T) / 0.1, y)
    got = T.prototype_loss(z, idx, y, P, clip_label, 2, 0.1, exclude_own=False)
    assert float(got) == pytest.approx(float(expect), rel=1e-5)


def test_the_own_video_is_left_out_of_the_target():
    """A window identical to its own clip prototype is rewarded by the usual
    class prototype; with its own video left out it has to resemble the OTHER
    video of its emotion, so the loss is higher."""
    P, clip_label = _two_emotions()
    z, idx, y = P[0:1].clone(), torch.tensor([0]), torch.tensor([0])
    own_in = T.prototype_loss(z, idx, y, P, clip_label, 2, 0.1, exclude_own=False)
    own_out = T.prototype_loss(z, idx, y, P, clip_label, 2, 0.1, exclude_own=True)
    assert float(own_out) > float(own_in)


def test_cross_correlation_separates_independent_branches_from_copies():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(512, 8, generator=g), torch.randn(512, 8, generator=g)
    assert float(T.cross_correlation_loss(a, b)) < 0.01
    assert float(T.cross_correlation_loss(a, a)) > 0.1


# --------------------------------------------------------------------------- #
#  The model
# --------------------------------------------------------------------------- #

def _maet(n_clips=5):
    torch.manual_seed(0)
    m = MAET(embed_dim=32)
    m.enable_stim_disentangle(n_clips)
    return m.eval()


def test_without_the_call_maet_is_the_published_model():
    m = MAET(embed_dim=32)
    assert m.proj_emo is None and m.proj_stim is None and m.head_clip is None


def test_both_branches_are_exposed_for_the_losses():
    m = _maet()
    m(eeg=torch.randn(4, 310))
    assert m.last_ze.shape == (4, 32) and m.last_zs.shape == (4, 32)
    assert m.head_clip.out_features == 5


def test_the_video_branch_plays_no_part_at_test_time():
    m = _maet()
    x = torch.randn(4, 310)
    before = m(eeg=x)[0]
    with torch.no_grad():
        m.proj_stim.weight.add_(1.0)
        m.head_clip.weight.add_(1.0)
    assert torch.equal(m(eeg=x)[0], before)


# --------------------------------------------------------------------------- #
#  The guard
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("kwargs,msg", [
    (dict(method="maet_at", modality="eeg"), "MAET only"),
    (dict(method="maet", modality="both"), "--modality eeg"),
    (dict(method="maet", modality="eeg", phases=2), "--phases 2"),
    (dict(method="maet", modality="eeg", mixup_alpha=0.2), "mixup"),
    (dict(method="maet", modality="eeg", distill="eye"), "--distill"),
    (dict(method="maet", modality="eeg", modality_dropout=0.3), "modality-dropout"),
])
def test_combinations_that_would_mismeasure_are_refused(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        T.check_sd(sd=True, **kwargs)


def test_off_is_always_allowed():
    T.check_sd("knn", "both", sd=False)


# --------------------------------------------------------------------------- #
#  run_fold
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def gpu(synthetic_ds):
    return T.GpuData(synthetic_ds, device="cpu")


@pytest.mark.parametrize("cell,n_clips", [("S3", 80), ("S4", 73)])
def test_run_fold_trains_and_records_the_diagnostics(gpu, synthetic_ds, cell, n_clips):
    """S4 holds out one clip per emotion: the video head must know only the 73
    training clips, so no held-out clip ever gets a class of its own."""
    kw = {"n_rounds": 1} if cell == "S4" else {}
    fold = build_folds(synthetic_ds, cell, seed=0, n_val_subjects=2, **kw)[0]
    row = T.run_fold(gpu, fold, "maet", HP, 0, SD)
    assert row["stim_disentangle"] is True and row["n_sd_clips"] == n_clips
    assert 0.0 <= row["clip_head_acc"] <= 1.0
    assert 0.0 <= row["clip_spread"] <= 2.0
    assert math.isfinite(row["accuracy"])


def test_plain_rows_keep_their_shape(gpu, synthetic_ds):
    fold = build_folds(synthetic_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = T.run_fold(gpu, fold, "maet", HP, 0, CFG)
    assert not any(k in row for k in ("stim_disentangle", "clip_spread",
                                      "clip_head_acc", "n_sd_clips"))


# --------------------------------------------------------------------------- #
#  The runner
# --------------------------------------------------------------------------- #

def test_the_flag_is_part_of_the_job_id_and_reaches_the_config():
    from seedvii.runner import Job, config_for_job

    plain = Job("S3", 0, 0, "maet", 9, "per_session", "eeg")
    sd = Job("S3", 0, 0, "maet", 9, "per_session", "eeg", stim_disentangle=True)
    assert "|sd" not in plain.id("f0") and sd.id("f0").endswith("|sd")
    args = argparse.Namespace(max_epochs=7, schedule_epochs=None, patience=3,
                              select_metric="accuracy", data_dir="/nonexistent")
    assert config_for_job(sd, args, "cpu").stim_disentangle is True


def test_the_runner_refuses_sd_on_a_multimodal_model(capsys):
    from seedvii import runner

    with pytest.raises(SystemExit):
        runner.main(["--data-dir", "/nonexistent", "--methods", "maet",
                     "--modality", "both", "--stim-disentangle", "--dry-run"])
    assert "--modality eeg" in capsys.readouterr().err
