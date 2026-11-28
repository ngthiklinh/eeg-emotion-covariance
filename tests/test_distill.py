"""In-fold distillation: a teacher that saw the eye guides an EEG-only student."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii.train import distillation_loss  # noqa: E402


def _kl_by_hand(s, t, T):
    p = torch.softmax(t / T, 1)
    return (T * T) * (p * (p.log() - torch.log_softmax(s / T, 1))).sum(1)


def test_matches_temperature_scaled_kl_by_hand():
    g = torch.Generator().manual_seed(0)
    s, t = torch.randn(5, 7, generator=g), torch.randn(5, 7, generator=g)
    assert distillation_loss(s, t, 4.0) == pytest.approx(float(_kl_by_hand(s, t, 4.0).mean()), rel=1e-5)


def test_zero_when_the_student_already_matches_the_teacher():
    t = torch.randn(6, 7, generator=torch.Generator().manual_seed(1))
    assert float(distillation_loss(t.clone(), t, 4.0)) == pytest.approx(0.0, abs=1e-6)


def test_equal_confidence_everywhere_is_the_unweighted_loss():
    """Normalising by the total weight means re-weighting changes WHICH windows
    count, never how much the term counts overall."""
    base = torch.tensor([3.0, 1.0, 0.0, -1.0, 0.5, 0.2, -2.0])
    t = torch.stack([base.roll(k) for k in range(4)])          # same entropy per row
    s = torch.randn(4, 7, generator=torch.Generator().manual_seed(2))
    assert float(distillation_loss(s, t, 4.0, confidence=True)) == pytest.approx(
        float(distillation_loss(s, t, 4.0)), rel=1e-5)


def test_a_window_the_teacher_is_unsure_of_carries_no_weight():
    s = torch.randn(2, 7, generator=torch.Generator().manual_seed(3))
    t = torch.stack([torch.zeros(7), torch.tensor([5.0, 0, 0, 0, 0, 0, 0])])
    alone = distillation_loss(s[1:], t[1:], 4.0)
    assert float(distillation_loss(s, t, 4.0, confidence=True)) == pytest.approx(float(alone), rel=1e-5)


def test_all_windows_uncertain_is_zero_and_still_differentiable():
    s = torch.randn(3, 7, requires_grad=True)
    loss = distillation_loss(s, torch.zeros(3, 7), 4.0, confidence=True)
    loss.backward()
    assert float(loss) == 0.0 and s.grad is not None


def test_the_constants_are_the_pre_registered_values():
    from seedvii.config import DISTILL_TEMP, DISTILL_WEIGHT, TEACHER_MODALITY_DROPOUT
    assert (DISTILL_TEMP, DISTILL_WEIGHT, TEACHER_MODALITY_DROPOUT) == (4.0, 1.0, 0.3)


# --------------------------------------------------------------------------- #
#  Configuration and the guard
# --------------------------------------------------------------------------- #

from seedvii.train import DISTILL_KINDS, TrainConfig, check_distill  # noqa: E402


def test_defaults_leave_every_existing_run_untouched():
    cfg = TrainConfig()
    assert (cfg.distill, cfg.distill_conf) == ("none", False)
    assert DISTILL_KINDS == ("none", "eye", "self")


@pytest.mark.parametrize("kwargs,msg", [
    (dict(method="maet_at", modality="eeg", distill="eye"), "MAET only"),
    (dict(method="vaswani", modality="eeg", distill="self"), "MAET only"),
    (dict(method="maet", modality="both", distill="eye"), "--modality eeg"),
    (dict(method="maet", modality="eeg", distill="eye", phases=2), "--phases 2"),
    (dict(method="maet", modality="eeg", distill="eye", mixup_alpha=0.2), "mixup"),
    (dict(method="maet", modality="eeg", distill="eye", modality_dropout=0.3), "modality-dropout"),
    (dict(method="maet", modality="eeg", distill="none", distill_conf=True), "--distill-conf"),
    (dict(method="maet", modality="eeg", distill="teacher"), "choose from"),
])
def test_combinations_that_would_mismeasure_are_refused(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        check_distill(**kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(method="maet", modality="eeg", distill="eye"),
    dict(method="maet", modality="eeg", distill="self"),
    dict(method="maet", modality="eeg", distill="eye", distill_conf=True),
    dict(method="knn", modality="both", distill="none"),
])
def test_legitimate_combinations_pass(kwargs):
    check_distill(**kwargs)
