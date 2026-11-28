"""Modality dropout, read for the EEG.

A model trained with modality dropout ran EEG-only on a share of its steps, so
it is also an EEG-only model; its test rows carry the score with the eye
withheld. That score is what lets an EEG-only baseline and a model trained
beside the eye be compared on the EEG alone -- the EEG-primary question.

The channel-token encoder's late mode also gets the EEG-dropped step it used to
refuse: the eye reaches the readout without the electrodes. The gate still has
no such path and is still refused.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii.config import EEG_DIM, EYE_DIM, N_CLASSES  # noqa: E402
from seedvii.metrics import METRICS, metric_value  # noqa: E402
from seedvii.models import Vaswani2017Encoder, check_eye_modality  # noqa: E402
from seedvii.train import (OneShotTestSet, TrainConfig, _predict_logits,  # noqa: E402
                           evaluate_once)

CFG = TrainConfig(modality="both", eye_mode="late", device="cpu")
CFG_MD = TrainConfig(modality="both", eye_mode="late", modality_dropout=0.3, device="cpu")


def _model(mode="late"):
    torch.manual_seed(0)
    m = Vaswani2017Encoder(embed_dim=32, depth=2, num_heads=4, eye_mode=mode)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for lin in (m.eye_net[0], m.eye_net[-1]):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g))
    return m.eval()


def _data(n=40):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(n, EEG_DIM, generator=g), torch.randn(n, EYE_DIM, generator=g),
            torch.arange(n) % N_CLASSES)


# --------------------------------------------------------------------------- #
#  The EEG-dropped step
# --------------------------------------------------------------------------- #

def test_late_mode_runs_an_eeg_dropped_step_on_the_eye_alone():
    m = _model("late")
    _, xy, _ = _data()
    logits, dom = m(None, xy)
    assert torch.allclose(logits, m.head(m.eye_net(xy)))
    assert dom is None


@pytest.mark.parametrize("mode", ["gate", "none"])
def test_without_a_late_path_an_eeg_dropped_step_is_still_refused(mode):
    m = Vaswani2017Encoder(embed_dim=32, depth=2, num_heads=4, eye_mode=mode)
    with pytest.raises(ValueError, match="EEG-primary"):
        m(None, torch.zeros(2, EYE_DIM))


def test_late_fusion_accepts_modality_dropout():
    check_eye_modality("vaswani", "both", "late", 0.3)


@pytest.mark.parametrize("combo,msg", [
    (("vaswani", "both", "gate", 0.3), "gate"),
    (("vaswani_at", "both", "late", 0.3), "domain head"),
])
def test_modality_dropout_without_an_eye_path_is_refused(combo, msg):
    with pytest.raises(ValueError, match=msg):
        check_eye_modality(*combo)


# --------------------------------------------------------------------------- #
#  The score with the eye withheld
# --------------------------------------------------------------------------- #

def test_a_modality_dropout_row_carries_the_eye_withheld_score():
    m = _model()
    xe, xy, y = _data()
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG_MD, batch=16)
    pred = _predict_logits(m, xe, xy, "eeg", 16).argmax(1)
    assert out["eeg_only"]["accuracy"] == pytest.approx(float((pred == y).float().mean()))
    assert len(out["eeg_only"]["per_class_acc"]) == N_CLASSES
    assert "macro_f1" in out["eeg_only"]


def test_without_modality_dropout_rows_keep_their_shape():
    """A model never trained without the eye is not an EEG-only model, and
    every existing row keeps its exact shape."""
    m = _model()
    xe, xy, y = _data()
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG, batch=16)
    assert "eeg_only" not in out


def test_the_extra_pass_does_not_change_a_single_headline_logit():
    m = _model()
    xe, xy, y = _data()
    silent = _predict_logits(m, xe, xy, "both", 16)
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG_MD, batch=16,
                        capture_predictions=True)
    assert torch.equal(out["_prediction_capture"]["logits"], silent)


# --------------------------------------------------------------------------- #
#  Reading it
# --------------------------------------------------------------------------- #

def test_eeg_metrics_on_an_eeg_only_row_are_its_own_metrics():
    row = {"modality": "eeg", "accuracy": 0.4, "macro_f1": 0.3, "per_class_acc": [0.5, 0.3]}
    assert metric_value(row, "eeg_accuracy") == 0.4
    assert metric_value(row, "eeg_macro_f1") == 0.3
    assert metric_value(row, "eeg_balanced") == pytest.approx(0.4)


def test_eeg_metrics_on_a_multimodal_row_read_the_eye_withheld_score():
    row = {"modality": "both", "accuracy": 0.46, "macro_f1": 0.4, "per_class_acc": [0.5, 0.5],
           "eeg_only": {"accuracy": 0.41, "macro_f1": 0.35, "per_class_acc": [0.2, 0.6]}}
    assert metric_value(row, "eeg_accuracy") == 0.41
    assert metric_value(row, "eeg_balanced") == pytest.approx(0.4)
    assert metric_value(row, "accuracy") == 0.46


def test_a_multimodal_row_without_the_score_cannot_answer():
    """p_eye's rows predate the extra pass: they must read as missing, never
    fall back to the multimodal score."""
    assert metric_value({"modality": "both", "accuracy": 0.46}, "eeg_accuracy") is None


def test_every_eeg_metric_is_offered_to_the_readers():
    assert {"eeg_accuracy", "eeg_balanced", "eeg_macro_f1"} <= set(METRICS)


def test_a_real_training_loop_runs_eeg_dropped_steps_through_late_fusion():
    """End to end: the loop's own modality dropout reaches the new path, and
    the run finishes. Before, every EEG-dropped step raised."""
    import random

    from seedvii.config import hp_grid
    from seedvii.train import train_model

    m = _model().train()
    seen = []
    fwd = m.forward

    def spy(eeg=None, eye=None, alpha=0.0):
        seen.append(eeg is None)
        return fwd(eeg, eye, alpha)

    m.forward = spy
    xe, xy, y = _data(48)
    random.seed(0)
    torch.manual_seed(0)
    cfg = TrainConfig(modality="both", eye_mode="late", modality_dropout=0.3,
                      device="cpu", max_epochs=4)
    fit = train_model(m, {"train": (xe, xy, y), "val": (xe, xy, y)}, cfg,
                      hp_grid()[16], batch=16, adversarial=False, n_domains=1)
    assert any(seen), "no EEG-dropped step reached the model"
    assert fit["epochs_run"] >= 1
