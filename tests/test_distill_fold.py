"""run_fold with a teacher: isolated RNG, no test data, the right teacher, the row."""
import math
import os
import sys
from dataclasses import replace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import seedvii.train as T  # noqa: E402
from seedvii.splits import build_folds  # noqa: E402

HP = {"embed_dim": 32, "lr": 3e-4, "weight_decay": 1e-4}
CFG = T.TrainConfig(max_epochs=2, patience=2, warmup_epochs=0, device="cpu",
                    normalizer="per_session")


@pytest.fixture(scope="module")
def setup(synthetic_ds):
    gpu = T.GpuData(synthetic_ds, device="cpu")
    fold = build_folds(synthetic_ds, "S3", seed=0, n_val_subjects=2)[0]
    return gpu, fold


def _run(setup, cfg):
    gpu, fold = setup
    return T.run_fold(gpu, fold, "maet", HP, 0, cfg, _prediction_capture=True)


def test_with_the_term_off_the_student_is_the_baseline_bit_for_bit(setup, monkeypatch):
    """The teacher's training draws no number the student would have drawn."""
    base = _run(setup, CFG)
    monkeypatch.setattr(T, "DISTILL_WEIGHT", 0.0)
    kd = _run(setup, replace(CFG, distill="eye"))
    assert torch.equal(kd["_prediction_capture"]["logits"],
                       base["_prediction_capture"]["logits"])


@pytest.mark.parametrize("kind,modality,mdrop", [("eye", "both", 0.3), ("self", "eeg", 0.0)])
def test_the_teacher_is_the_one_asked_for(setup, monkeypatch, kind, modality, mdrop):
    seen = []
    real = T.train_model

    def spy(model, data, cfg, *a, **k):
        seen.append((cfg.modality, cfg.modality_dropout, "teacher_logits" in data))
        return real(model, data, cfg, *a, **k)

    monkeypatch.setattr(T, "train_model", spy)
    _run(setup, replace(CFG, distill=kind))
    assert seen[0] == (modality, mdrop, False)       # teacher: no logits of its own
    assert seen[1] == ("eeg", 0.0, True)              # student: EEG only, with the teacher


def test_the_teacher_never_sees_the_test_subject(setup):
    """Poison the test subject's features: a teacher that touched them would
    produce NaN logits on its own training windows."""
    gpu, fold = setup
    m = gpu.subject == fold.test_subject
    saved = gpu.X_eeg[m].clone(), gpu.X_eye[m].clone()
    gpu.X_eeg[m] = float("nan")
    gpu.X_eye[m] = float("nan")
    try:
        row = T.run_fold(gpu, fold, "maet", HP, 0, replace(CFG, distill="eye"))
    finally:
        gpu.X_eeg[m], gpu.X_eye[m] = saved
    assert math.isfinite(row["teacher_entropy_train"])
    assert math.isfinite(row["teacher_entropy_val"])


def test_distillation_rows_carry_the_teacher_and_plain_rows_do_not(setup):
    kd = _run(setup, replace(CFG, distill="eye", distill_conf=True))
    for k in ("distill", "distill_conf", "distill_weight", "distill_temp",
              "teacher_best_val", "teacher_best_epoch", "teacher_val_accuracy",
              "teacher_entropy_train", "teacher_entropy_val"):
        assert k in kd, k
    assert (kd["distill"], kd["distill_conf"]) == ("eye", True)
    assert 0.0 <= kd["teacher_entropy_train"] <= math.log(7) + 1e-6
    assert not any(k.startswith(("teacher_", "distill")) for k in _run(setup, CFG))


def test_run_fold_refuses_a_distilled_multimodal_student(setup):
    gpu, fold = setup
    with pytest.raises(ValueError, match="--modality eeg"):
        T.run_fold(gpu, fold, "maet", HP, 0, replace(CFG, modality="both", distill="eye"))


def test_distillation_runs_on_an_s4_fold(setup, synthetic_ds):
    """kdg_eeg trains the teacher on S3'/S4 folds, where the test clips are held
    out of training for every subject. The S3 tests above never reach that path."""
    gpu, _ = setup
    fold = build_folds(synthetic_ds, "S4", seed=0, n_val_subjects=2, n_rounds=1)[0]
    row = T.run_fold(gpu, fold, "maet", HP, 0, replace(CFG, distill="eye"))
    assert row["cell"] == "S4"
    assert math.isfinite(row["teacher_entropy_train"]) and math.isfinite(row["accuracy"])
