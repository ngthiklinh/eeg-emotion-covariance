"""Two-phase training, as section IV-A describes it.

    Phase 1  train the whole model on EEG + eye jointly
    Phase 2  freeze the entire backbone; tune only the emotional prompts and the
             single-modality classifier

This matters for one specific claim.  Our single-phase EEG-only harness reaches
27.82 % against the paper's 40.90 %, but the paper's training procedure is
two-phase and its training code was never released.  Saying 40.90 % is not
reproducible is only defensible once the procedure it describes has actually been
run -- so this exists to make that claim falsifiable rather than assumed.

The load-bearing invariant is that Phase 2 changes *nothing* except the prompts
and the readout head.  If the backbone moves, it is not prompt tuning and the
comparison is void.
"""

import numpy as np
import pytest
import torch

from seedvii.config import ALL_CLIPS, CLIP_LABEL, CLIP_SESSION, EEG_DIM, EYE_DIM
from seedvii.data import Dataset
from seedvii.models import build_model
from seedvii.runner import Job
from seedvii.splits import build_folds
from seedvii.train import (GpuData, TrainConfig, freeze_for_prompt_tuning, run_fold,
                           trainable_parameter_names)

HP = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}


@pytest.fixture(scope="module")
def tiny_ds() -> Dataset:
    rng = np.random.default_rng(11)
    subjects = list(range(1, 7))
    t = 3
    Xe, Xy, y, clip, sess, subj = [], [], [], [], [], []
    for s in subjects:
        for c in ALL_CLIPS:
            Xe.append(rng.standard_normal((t, EEG_DIM), dtype=np.float32))
            Xy.append(rng.standard_normal((t, EYE_DIM), dtype=np.float32))
            y.append(np.full(t, CLIP_LABEL[c], dtype=np.int64))
            clip.append(np.full(t, c, dtype=np.int64))
            sess.append(np.full(t, CLIP_SESSION[c], dtype=np.int64))
            subj.append(np.full(t, s, dtype=np.int64))
    return Dataset(np.vstack(Xe), np.vstack(Xy), np.concatenate(y), np.concatenate(clip),
                   np.concatenate(sess), np.concatenate(subj), subjects)


@pytest.fixture(scope="module")
def gpu(tiny_ds):
    return GpuData(tiny_ds, device="cpu")


def _cfg(**kw):
    base = dict(max_epochs=2, patience=2, warmup_epochs=1, device="cpu", modality="eeg")
    base.update(kw)
    return TrainConfig(**base)


# --------------------------------------------------------------------------- #
#  Prompt parameters must exist before they can be tuned
# --------------------------------------------------------------------------- #

def test_prompt_model_has_per_block_eeg_prompts():
    m = build_model("maet", HP, num_domains=2, prompt=True)
    names = [n for n, _ in m.named_parameters() if "eeg_prompt" in n]
    assert len(names) >= 1, "no eeg_prompt parameters were created"


def test_default_model_has_no_prompts():
    """prompt=False is the default; the 1-phase runs must be unaffected."""
    m = build_model("maet", HP, num_domains=2)
    assert not [n for n, _ in m.named_parameters() if "prompt" in n]


# --------------------------------------------------------------------------- #
#  Freezing
# --------------------------------------------------------------------------- #

def test_freeze_leaves_only_prompts_and_the_eeg_head_trainable():
    m = build_model("maet", HP, num_domains=2, prompt=True)
    freeze_for_prompt_tuning(m, readout="eeg")
    trainable = trainable_parameter_names(m)
    assert trainable, "everything was frozen; Phase 2 would be a no-op"
    for n in trainable:
        assert "eeg_prompt" in n or "head_eeg" in n, f"{n} must stay frozen"
    assert any("eeg_prompt" in n for n in trainable)
    assert any("head_eeg" in n for n in trainable)


def test_freeze_is_a_small_fraction_of_the_model():
    m = build_model("maet", HP, num_domains=2, prompt=True)
    total = sum(p.numel() for p in m.parameters())
    freeze_for_prompt_tuning(m, readout="eeg")
    tunable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert 0 < tunable < 0.2 * total, f"tuning {tunable}/{total} is not prompt tuning"


def test_freeze_rejects_an_unknown_readout():
    m = build_model("maet", HP, num_domains=2, prompt=True)
    with pytest.raises(ValueError, match="readout"):
        freeze_for_prompt_tuning(m, readout="both")


# --------------------------------------------------------------------------- #
#  The invariant that makes the comparison meaningful
# --------------------------------------------------------------------------- #

def test_phase_two_does_not_move_the_backbone(gpu, tiny_ds):
    """If any frozen weight changes, this is fine-tuning, not prompt tuning."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2),
                   _debug_capture=True)
    before, after = row["_debug_backbone"]
    assert before, "no frozen parameters were captured"
    changed = [n for n in before if not torch.allclose(before[n], after[n])]
    assert not changed, f"backbone moved during Phase 2: {changed[:5]}"


def test_phase_two_actually_changes_the_prompts(gpu, tiny_ds):
    """The complement: a frozen backbone is useless if nothing trains either."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2),
                   _debug_capture=True)
    before, after = row["_debug_tunable"]
    assert before, "nothing was trainable in Phase 2"
    moved = [n for n in before if not torch.allclose(before[n], after[n])]
    assert moved, "Phase 2 trained nothing; the prompts never moved"


# --------------------------------------------------------------------------- #
#  Bookkeeping
# --------------------------------------------------------------------------- #

def test_two_phase_row_records_both_phases(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2))
    assert row["phases"] == 2
    assert row["phase1_epochs"] >= 1
    assert row["phase1_modality"] == "both"
    assert row["modality"] == "eeg", "the reported readout is EEG-only"
    assert 0.0 <= row["accuracy"] <= 1.0


def test_single_phase_row_is_unchanged(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg())
    assert row["phases"] == 1
    assert 0.0 <= row["accuracy"] <= 1.0


def test_two_phase_touches_the_test_set_exactly_once(gpu, tiny_ds):
    """Two training stages, still one read.  OneShotTestSet raises on a second."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2))
    assert np.isfinite(row["accuracy"])       # would have raised on a double read


def test_job_id_separates_the_phase_counts():
    a = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg")
    b = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", phases=2)
    assert a.id("k") != b.id("k")
    assert b.id("k").endswith("|p2")
    assert "|p" not in a.id("k").rsplit("|", 1)[-1]


def test_runner_refuses_two_phase_with_a_multimodal_readout(synthetic_ds, monkeypatch, tmp_path):
    """Phase 2 tunes a *single*-modality head, so --modality both has nothing to
    freeze toward. Without this the failure lands per-job: 360 error rows and a
    burnt run instead of an immediate refusal."""
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    with pytest.raises(SystemExit, match="phases"):
        R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                "--cells", "S3", "--methods", "maet", "--phases", "2",
                "--modality", "both", "--dry-run"])


def test_runner_accepts_two_phase_with_an_eeg_readout(synthetic_ds, monkeypatch, tmp_path):
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    rc = R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                 "--cells", "S3", "--methods", "maet", "--phases", "2",
                 "--modality", "eeg", "--dry-run"])
    assert rc == 0


# --------------------------------------------------------------------------- #
#  Cross-subject: Phase 2 without prompts
# --------------------------------------------------------------------------- #

def test_phase_two_without_prompts_tunes_only_the_readout_head():
    """Section V-A drops 'emotional prompt tuning' outside V-B, but Phase 2 also
    trains "the classifier of a single modality" -- and head_eeg receives no
    gradient from multimodal training, so the stage must still run.  Dropping the
    prompts leaves a linear probe on a frozen multimodal backbone."""
    m = build_model("maet", HP, num_domains=2, prompt=False)
    assert not [n for n, _ in m.named_parameters() if "prompt" in n]
    freeze_for_prompt_tuning(m, readout="eeg")
    trainable = trainable_parameter_names(m)
    assert trainable, "nothing trainable: Phase 2 would be a no-op"
    assert all("head_eeg" in n for n in trainable), trainable


def test_phases_two_defaults_to_no_prompts(gpu, tiny_ds):
    """Cross-subject is the common case, and it does not use prompts."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2))
    assert row["prompt"] is False
    assert row["phases"] == 2


def test_prompts_are_opt_in(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2, prompt=True))
    assert row["prompt"] is True


def test_backbone_frozen_in_both_variants(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    for prompt in (False, True):
        row = run_fold(gpu, fold, "maet", HP, seed=0,
                       cfg=_cfg(phases=2, prompt=prompt), _debug_capture=True)
        before, after = row["_debug_backbone"]
        moved = [n for n in before if not torch.allclose(before[n], after[n])]
        assert not moved, f"prompt={prompt}: backbone moved: {moved[:3]}"
        tb, ta = row["_debug_tunable"]
        assert [n for n in tb if not torch.allclose(tb[n], ta[n])], \
            f"prompt={prompt}: nothing trained"


def test_job_id_separates_prompt_from_no_prompt():
    a = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", phases=2)
    b = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", phases=2, prompt=True)
    assert a.id("k") != b.id("k")


def test_phase_two_does_not_move_the_backbone_buffers(gpu, tiny_ds):
    """requires_grad=False stops gradients, not BatchNorm running statistics.

    train_model calls model.train() every epoch, so the frozen backbone's BN kept
    updating running_mean/running_var/num_batches_tracked throughout Phase 2 --
    the normalization drifted while the weights sat still.  The parameter test
    could never see it, because buffers are not parameters.  A linear probe on a
    frozen backbone must run that backbone in eval mode.
    """
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0, cfg=_cfg(phases=2),
                   _debug_capture=True)
    before, after = row["_debug_buffers"]
    assert before, "no buffers captured"
    moved = [n for n in before
             if not torch.equal(before[n].float(), after[n].float())]
    assert not moved, f"backbone buffers drifted during Phase 2: {moved}"
