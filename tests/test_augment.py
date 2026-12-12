"""Input-space augmentation.

Every regularizer the harness had before this was parameter-space -- dropout,
stochastic depth, weight decay -- and all of them moved S3 by +-0.5 pp.  These
act on the examples instead, which is the axis the measurements point at: S1
fits at 99.30 % while S2p reaches 46.54 %, and 20x more windows (S5 vs S2) buys
0.5 pp.  The model is short of *distinct* examples, not of samples.
"""
import numpy as np
import pytest
import torch

from seedvii.config import EEG_DIM, EYE_DIM
from seedvii.train import N_BANDS, N_CHANNELS, TrainConfig, augment_eeg, mixup_batch


def test_defaults_are_an_exact_no_op():
    """A run passing none of these must be bit-identical to before."""
    x = torch.randn(16, EEG_DIM)
    assert augment_eeg(x, 0.0, 0.0) is x
    xe, xy, perm, lam = mixup_batch(x, torch.randn(16, EYE_DIM), 0.0)
    assert xe is x and perm is None and lam == 1.0
    c = TrainConfig()
    assert (c.mixup_alpha, c.input_noise, c.channel_dropout) == (0.0, 0.0, 0.0)


def test_input_noise_perturbs_without_shifting_the_mean():
    torch.manual_seed(0)
    x = torch.zeros(4096, EEG_DIM)
    out = augment_eeg(x, 0.5, 0.0)
    assert not torch.equal(out, x)
    assert abs(float(out.mean())) < 0.02          # zero-mean additive
    assert abs(float(out.std()) - 0.5) < 0.02


def test_channel_dropout_zeroes_a_channel_in_every_band():
    """The DE vector is band-major (b*62 + c), so dropping channel c must remove
    it from all 5 bands at once -- a bad electrode is not band-selective."""
    torch.manual_seed(0)
    x = torch.ones(64, EEG_DIM)
    out = augment_eeg(x, 0.0, 0.5).view(64, N_BANDS, N_CHANNELS)
    per_channel = out.sum(dim=1)                  # (B, 62), 0 or 5
    assert set(per_channel.unique().tolist()) <= {0.0, float(N_BANDS)}, \
        "a channel was dropped from some bands but not others"
    assert (per_channel == 0).any(), "nothing was dropped at p=0.5"


def test_channel_dropout_rate_is_approximately_honoured():
    torch.manual_seed(0)
    out = augment_eeg(torch.ones(2000, EEG_DIM), 0.0, 0.3)
    frac = float((out.view(2000, N_BANDS, N_CHANNELS).sum(1) == 0).float().mean())
    assert 0.27 < frac < 0.33, frac


def test_channel_dropout_leaves_the_eye_branch_alone():
    """augment_eeg only ever sees the 310-d EEG vector."""
    xy = torch.randn(8, EYE_DIM)
    before = xy.clone()
    augment_eeg(torch.randn(8, EEG_DIM), 0.1, 0.5)
    assert torch.equal(xy, before)


def test_mixup_is_a_convex_combination_with_a_shuffled_copy():
    torch.manual_seed(0)
    np.random.seed(0)
    xe, xy = torch.randn(32, EEG_DIM), torch.randn(32, EYE_DIM)
    mxe, mxy, perm, lam = mixup_batch(xe, xy, 0.4)
    assert 0.0 <= lam <= 1.0
    assert perm is not None and perm.shape == (32,)
    assert sorted(perm.tolist()) == list(range(32)), "perm must be a permutation"
    assert torch.allclose(mxe, lam * xe + (1 - lam) * xe[perm], atol=1e-6)
    assert torch.allclose(mxy, lam * xy + (1 - lam) * xy[perm], atol=1e-6)


def test_mixup_mixes_both_modalities_with_the_same_pairing_and_lambda():
    """Mixing EEG against one partner and eye against another would fabricate
    a sample whose two halves came from different trials."""
    torch.manual_seed(0)
    np.random.seed(1)
    xe, xy = torch.randn(16, EEG_DIM), torch.randn(16, EYE_DIM)
    mxe, mxy, perm, lam = mixup_batch(xe, xy, 0.4)
    assert torch.allclose(mxe, lam * xe + (1 - lam) * xe[perm], atol=1e-6)
    assert torch.allclose(mxy, lam * xy + (1 - lam) * xy[perm], atol=1e-6)


@pytest.mark.parametrize("kw,suffix", [
    ({"mixup_alpha": 0.3}, "|mx0.3"),
    ({"input_noise": 0.05}, "|in0.05"),
    ({"channel_dropout": 0.1}, "|cd0.1"),
])
def test_each_arm_gets_its_own_job_id(kw, suffix):
    from seedvii.runner import Job
    base = Job("S3", 0, 0, "maet", 0, "per_session", "eeg")
    arm = Job("S3", 0, 0, "maet", 0, "per_session", "eeg", **kw)
    assert arm.id("f").endswith(suffix)
    assert arm.id("f") != base.id("f")
    assert "|mx" not in base.id("f") and "|in" not in base.id("f")


def test_runner_refuses_an_impossible_channel_dropout(synthetic_ds, monkeypatch, tmp_path):
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    with pytest.raises(SystemExit, match="probability"):
        R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                "--channel-dropout", "1.5", "--dry-run"])
    with pytest.raises(SystemExit, match="negative"):
        R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o2"),
                "--mixup-alpha", "-1", "--dry-run"])


def test_augmentation_runs_end_to_end_and_reaches_the_row(synthetic_ds):
    from seedvii.splits import build_folds
    from seedvii.train import GpuData, run_fold
    gpu = GpuData(synthetic_ds, device="cpu")
    fold = build_folds(synthetic_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=TrainConfig(max_epochs=2, schedule_epochs=2, patience=2,
                                           warmup_epochs=1, device="cpu", modality="eeg",
                                           mixup_alpha=0.3, input_noise=0.05,
                                           channel_dropout=0.1))
    assert np.isfinite(row["accuracy"])
    assert row["mixup_alpha"] == 0.3
    assert row["input_noise"] == 0.05
    assert row["channel_dropout"] == 0.1
