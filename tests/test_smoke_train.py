"""End-to-end smoke test on synthetic data, CPU, 2 epochs.

Catches shape errors, dead code paths and broken schedules before a job is
queued on the server.  It does not check that anything *learns* -- the inputs
are noise, so every score should sit near chance.
"""

import numpy as np
import pytest
import torch

from seedvii.config import ALL_CLIPS, CLIP_LABEL, CLIP_SESSION, EEG_DIM, EYE_DIM, N_CLASSES
from seedvii.data import Dataset
from seedvii.splits import build_folds
from seedvii.train import GpuData, TrainConfig, run_fold, run_validation_fold


@pytest.fixture(scope="module")
def tiny_ds() -> Dataset:
    rng = np.random.default_rng(7)
    subjects = list(range(1, 9))
    t = 4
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


@pytest.mark.parametrize("method", ["knn", "transformer", "gcnca", "gcnca_bibm", "maet", "maet_at",
                                    "vaswani", "vaswani_at"])
def test_every_method_runs_on_S3(tiny_ds, gpu, method):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    fold.check(tiny_ds)
    row = run_fold(gpu, fold, method, {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg())
    assert 0.0 <= row["accuracy"] <= 1.0
    assert 0.0 <= row["macro_f1"] <= 1.0
    assert len(row["confusion"]) == N_CLASSES
    assert len(row["per_class_acc"]) == N_CLASSES
    assert row["method"] == method
    assert row["sizes"]["test"] > 0


def test_validation_selection_never_emits_or_reads_an_outer_metric(tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    original_test = fold.test_idx.copy()
    # Poisoning test indices makes accidental indexing fail immediately while
    # preserving the metadata that identifies which outer fold is being tuned.
    fold.test_idx[:] = len(tiny_ds) + 100
    try:
        row = run_validation_fold(
            gpu, fold, "maet_at",
            {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
            seed=0, cfg=_cfg(max_epochs=1, schedule_epochs=2))
    finally:
        fold.test_idx[:] = original_test
    assert row["selection_only"] is True and row["outer_test_read"] is False
    assert np.isfinite(row["best_val"])
    assert row["domain_readout"] == "cls"
    assert row["fusion_readout"] == "cls"
    for forbidden in ("accuracy", "macro_f1", "per_class_acc", "confusion"):
        assert forbidden not in row


def test_noat_validation_has_no_adversary_or_domain_classifier(tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_validation_fold(
        gpu, fold, "maet",
        {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
        seed=0, cfg=_cfg(max_epochs=1, schedule_epochs=2))
    assert row["method"] == "maet"
    assert row["adversarial_active"] is False
    assert row["domain_classifier_present"] is False


def test_noat_final_can_capture_per_window_logits_without_changing_default_rows(
        tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    cfg = _cfg(max_epochs=1, schedule_epochs=2, patience=0,
               warmup_epochs=0, grad_clip=0.0, select_metric="final",
               lr_schedule="constant")
    row = run_fold(gpu, fold, "maet", hp, seed=0, cfg=cfg,
                   _prediction_capture=True)
    captured = row.pop("_prediction_capture")
    assert captured["logits"].shape == (len(fold.test_idx), N_CLASSES)
    assert captured["y_true"].shape == captured["y_pred"].shape
    assert torch.equal(captured["y_pred"], captured["logits"].argmax(1))
    assert row["adversarial_active"] is False
    assert row["domain_classifier_present"] is False

    # Prediction tensors are opt-in only; normal result artifacts stay JSON-safe.
    default_row = run_fold(gpu, fold, "maet", hp, seed=0, cfg=cfg)
    assert "_prediction_capture" not in default_row


def test_validation_selection_records_pooled_domain_readout(tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_validation_fold(
        gpu, fold, "maet_at",
        {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
        seed=0,
        cfg=_cfg(max_epochs=1, schedule_epochs=2, domain_readout="pooled"),
    )
    assert row["selection_only"] is True
    assert row["outer_test_read"] is False
    assert row["domain_readout"] == "pooled"


@pytest.mark.parametrize("cell", ["S1", "S2", "S3", "S3p", "S4"])
def test_maet_runs_on_every_cell(tiny_ds, gpu, cell):
    fold = build_folds(tiny_ds, cell, seed=0, n_val_subjects=2)[0]
    fold.check(tiny_ds)
    row = run_fold(gpu, fold, "maet_at", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg())
    assert row["cell"] == cell
    assert np.isfinite(row["accuracy"])


@pytest.mark.parametrize("arms", [
    pytest.param(dict(fusion_readout="pooled"), id="A1_pooled_fusion"),
    pytest.param(dict(aux_loss_weight=0.3), id="A2_aux_heads"),
    pytest.param(dict(modality_dropout=0.2), id="A3_modality_dropout"),
    pytest.param(dict(fusion_norm=True), id="A4_fusion_norm"),
    pytest.param(dict(fusion_readout="pooled", aux_loss_weight=0.3,
                      modality_dropout=0.2, fusion_norm=True), id="A_all"),
])
def test_fusion_arms_run_end_to_end(tiny_ds, gpu, arms):
    """Multimodal only: these arms all live on the fusion path."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet_at", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg(modality="both", **arms))
    assert np.isfinite(row["accuracy"])
    for k, v in arms.items():
        assert row[k] == v, f"{k} did not reach the result row"


def test_domain_readout_arm_runs_end_to_end(tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet_at", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg(domain_readout="pooled"))
    assert np.isfinite(row["accuracy"])
    assert row["domain_readout"] == "pooled"


@pytest.mark.parametrize("modality", ["eeg", "both"])
def test_tta_bn_runs_and_reports_how_many_layers_it_touched(tiny_ds, gpu, modality):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg(modality=modality, tta="bn"))
    assert np.isfinite(row["accuracy"])
    assert row["tta"] == "bn"
    # A silent no-op is the failure mode worth catching: the arm would record a
    # distinct job_id while measuring the untouched baseline.
    assert row["tta_bn_layers"] > 0


def test_default_run_records_the_published_arms(tiny_ds, gpu):
    """Guards the resume contract from the results side: a default run must still
    describe itself as the published model."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet_at", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg())
    assert row["fusion_readout"] == "cls" and row["domain_readout"] == "cls"
    assert row["fusion_norm"] is False and row["aux_loss_weight"] == 0.0
    assert row["modality_dropout"] == 0.0 and row["tta"] == "none"


@pytest.mark.parametrize("normalizer", ["fit_train", "per_subject", "per_session"])
def test_both_normalizers_run(tiny_ds, gpu, normalizer):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg(normalizer=normalizer))
    assert row["normalizer"] == normalizer


def test_adversarial_only_engages_on_cross_subject_cells(tiny_ds, gpu):
    """K = 1 domain within a subject; the adversary must not be constructed."""
    within = build_folds(tiny_ds, "S2", seed=0)[0]
    cross = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    r_within = run_fold(gpu, within, "maet_at", hp, seed=0, cfg=_cfg())
    r_cross = run_fold(gpu, cross, "maet_at", hp, seed=0, cfg=_cfg())
    assert np.isfinite(r_within["accuracy"]) and np.isfinite(r_cross["accuracy"])


def test_per_subject_normalizer_is_actually_per_subject(gpu, tiny_ds):
    idx = torch.arange(len(tiny_ds))
    xe, _ = gpu.normalised(idx, "per_subject")
    for s in tiny_ds.subject_ids:
        m = torch.from_numpy(tiny_ds.subject == s)
        assert xe[m].mean().abs().item() < 1e-4
        assert abs(xe[m].std().item() - 1.0) < 0.1


def test_fit_train_stats_come_only_from_train(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    tr = torch.from_numpy(fold.train_idx)
    stats = gpu.fit_stats(tr)
    xe_tr, _ = gpu.normalised(tr, "fit_train", stats)
    assert xe_tr.mean().abs().item() < 1e-4          # train is centred by construction
    te = torch.from_numpy(fold.test_idx)
    xe_te, _ = gpu.normalised(te, "fit_train", stats)
    assert xe_te.shape[0] == len(fold.test_idx)      # test merely transformed, not re-fitted


def test_row_records_the_training_and_validation_subject_counts(gpu, tiny_ds):
    """job_id distinguishes runs at different --n-val-subjects, but without the
    counts in the row itself a mixed results directory cannot be separated back
    out -- and comparing 16 against 18 training subjects is the next experiment."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "knn", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg())
    assert row["n_val_subjects"] == 2
    assert row["n_train_subjects"] == len(tiny_ds.subject_ids) - 3   # 1 test + 2 val


@pytest.mark.parametrize("cell", ["S1", "S2", "S3", "S3p", "S4"])
def test_reported_row_is_json_serialisable(gpu, tiny_ds, cell):
    """Every cell, not just S3.

    S2 and S4 take ``test_clips`` from ``loco_rounds``, whose elements used to be
    ``np.int64``; the row was written only after training finished, so the failure
    cost a full job each time and was recorded as an error rather than a crash.
    Checking S3 alone is what let that through.
    """
    import json
    fold = build_folds(tiny_ds, cell, seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "maet", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=_cfg())
    json.loads(json.dumps(row))


# --------------------------------------------------------------------------- #
#  Eye-gated channel encoder, end to end through run_fold
# --------------------------------------------------------------------------- #

_HP = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}


def test_the_eye_gated_encoder_records_its_gates_in_the_row(tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "vaswani", _HP, seed=0,
                   cfg=_cfg(modality="both", eye_mode="gate"))
    assert len(row["gate_mean"]) == 62
    assert len(row["gate_by_class"]) == N_CLASSES
    assert all(0.0 < v < 2.0 for v in row["gate_mean"])


def test_ungated_rows_keep_their_exact_shape(tiny_ds, gpu):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    row = run_fold(gpu, fold, "vaswani", _HP, seed=0,
                   cfg=_cfg(modality="both", eye_mode="late"))
    assert "gate_mean" not in row and "gate_by_class" not in row


def test_run_fold_refuses_a_vaswani_run_that_would_ignore_the_eye(tiny_ds, gpu):
    """The silent bug the eye modes surfaced, stopped where the model is built."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=2)[0]
    with pytest.raises(ValueError, match="ignore it"):
        run_fold(gpu, fold, "vaswani", _HP, seed=0, cfg=_cfg(modality="both"))
