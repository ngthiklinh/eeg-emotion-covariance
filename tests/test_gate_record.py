"""The eye gates are recorded at test time, and recording them changes nothing.

The eye-gated encoder is pitched as readable -- which electrodes the eye
up-weights, for which emotion -- so its test rows must carry the gates. Two
constraints make that less trivial than it looks: the test set is one-shot
(consume() works exactly once), so the gates must come from the same single
prediction pass; and the recording must be purely observational, so a run that
records produces bit-for-bit the numbers of a run that does not.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii.config import EEG_DIM, EYE_DIM, N_CLASSES  # noqa: E402
from seedvii.models import Vaswani2017Encoder  # noqa: E402
from seedvii.train import (OneShotTestSet, TrainConfig, _predict_logits,  # noqa: E402
                           evaluate_once)

CFG = TrainConfig(modality="both", eye_mode="gate", device="cpu")


def _setup(mode="gate", n=40, classes=N_CLASSES):
    torch.manual_seed(0)
    m = Vaswani2017Encoder(embed_dim=32, depth=2, num_heads=4, eye_mode=mode)
    if m.eye_net is not None:
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for lin in (m.eye_net[0], m.eye_net[-1]):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g))
    g = torch.Generator().manual_seed(1)
    xe = torch.randn(n, EEG_DIM, generator=g)
    xy = torch.randn(n, EYE_DIM, generator=g)
    y = torch.arange(n) % classes
    return m, xe, xy, y


def _direct_gates(m, xy):
    with torch.no_grad():
        return 1.0 + torch.tanh(m.eye_net(xy))


def test_a_gated_model_records_one_mean_gate_per_electrode():
    m, xe, xy, y = _setup()
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG, batch=16)
    assert len(out["gate_mean"]) == 62
    assert torch.allclose(torch.tensor(out["gate_mean"]), _direct_gates(m, xy).mean(0),
                          atol=1e-5)


def test_gates_are_split_by_the_true_class():
    m, xe, xy, y = _setup()
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG, batch=16)
    g = _direct_gates(m, xy)
    assert len(out["gate_by_class"]) == N_CLASSES
    for c in range(N_CLASSES):
        assert torch.allclose(torch.tensor(out["gate_by_class"][c]), g[y == c].mean(0),
                              atol=1e-5), c


def test_every_test_window_is_counted_across_ragged_batches():
    """40 windows in batches of 16 is 16 + 16 + 8; dropping the short last
    batch would silently bias the class means."""
    m, xe, xy, y = _setup(n=40)
    gates = []
    _predict_logits(m, xe, xy, "both", 16, gates=gates)
    assert sum(t.shape[0] for t in gates) == 40


def test_recording_does_not_change_a_single_logit():
    m, xe, xy, y = _setup()
    silent = _predict_logits(m, xe, xy, "both", 16)
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG, batch=16,
                        capture_predictions=True)
    assert torch.equal(out["_prediction_capture"]["logits"], silent)


def test_recording_draws_no_random_numbers():
    m, xe, xy, y = _setup()
    before = torch.get_rng_state()
    evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG, batch=16)
    assert torch.equal(torch.get_rng_state(), before)


def test_a_class_absent_from_the_test_set_is_none_not_nan():
    m, xe, xy, y = _setup(classes=6)                   # class 6 never appears
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), CFG, batch=16)
    assert out["gate_by_class"][6] is None
    assert all(v is not None for v in out["gate_by_class"][:6])


@pytest.mark.parametrize("mode", ["none", "late"])
def test_ungated_models_record_nothing(mode):
    m, xe, xy, y = _setup(mode)
    cfg = TrainConfig(modality="eeg" if mode == "none" else "both",
                      eye_mode=mode, device="cpu")
    out = evaluate_once(m, OneShotTestSet((xe, xy, y)), cfg, batch=16)
    assert "gate_mean" not in out and "gate_by_class" not in out
