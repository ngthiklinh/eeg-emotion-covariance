"""Primary-source variants in cross-subject MAET training.

The paper and the official README do not implement domain scheduling in the
same way, and neither source publishes how AdamW parameter groups were built.
These tests keep those alternatives functional and prevent a flag from being
recorded while silently executing the default arm.
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from seedvii.train import (dann_lambda, domain_alpha,
                           domain_classification_loss, els_gamma,
                           make_optimizer, train_model, TrainConfig)


def test_readme_alpha_is_constant_within_epoch_and_matches_released_snippet():
    expected = 2.0 / (1.0 + math.exp(-10.0 * 3 / 10)) - 1.0
    a = domain_alpha("readme_epoch", step=1, total_steps=100,
                     epoch=3, total_epochs=10)
    b = domain_alpha("readme_epoch", step=99, total_steps=100,
                     epoch=3, total_epochs=10)
    assert a == pytest.approx(expected)
    assert b == pytest.approx(expected)


def test_paper_alpha_uses_optimizer_step_not_epoch():
    got = domain_alpha("paper_step", step=37, total_steps=100,
                       epoch=0, total_epochs=10)
    assert got == pytest.approx(dann_lambda(37, 100))


def test_readme_domain_loss_matches_its_label_smoothing_code():
    logits = torch.tensor([[2.0, -1.0, 0.5], [-0.2, 0.1, 1.3]])
    target = torch.tensor([0, 2])
    epoch, epochs, k = 4, 10, 3
    epsilon = (k - 1) / k * epoch / epochs
    logp = F.log_softmax(logits, dim=1)
    expected = epsilon * (-logp.mean(1).mean()) + (1.0 - epsilon) * F.nll_loss(logp, target)
    got = domain_classification_loss(
        logits, target, mode="readme_epoch", step=7, total_steps=20,
        epoch=epoch, total_epochs=epochs, n_domains=k)
    assert got == pytest.approx(expected)


def test_paper_domain_loss_matches_equation_11_soft_targets():
    logits = torch.tensor([[2.0, -1.0, 0.5], [-0.2, 0.1, 1.3]])
    target = torch.tensor([0, 2])
    step, total, k = 7, 20, 3
    gamma = els_gamma(step, total, k)
    soft = torch.full((2, k), (1.0 - gamma) / (k - 1))
    soft.scatter_(1, target[:, None], gamma)
    expected = -(soft * F.log_softmax(logits, dim=1)).sum(1).mean()
    got = domain_classification_loss(
        logits, target, mode="paper_step", step=step, total_steps=total,
        epoch=4, total_epochs=10, n_domains=k)
    assert got == pytest.approx(expected)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix = nn.Parameter(torch.ones(2, 2))
        self.bias = nn.Parameter(torch.ones(2))

    def no_weight_decay(self):
        return {"bias"}


def test_all_scope_decays_every_trainable_parameter():
    model = _Tiny()
    hp = {"lr": 1e-4, "weight_decay": 0.1}
    opt = make_optimizer(model, hp, "all")
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert {id(p) for p in opt.param_groups[0]["params"]} == {
        id(p) for p in model.parameters()}


def test_split_scope_exempts_bias_and_one_dimensional_parameters():
    model = _Tiny()
    hp = {"lr": 1e-4, "weight_decay": 0.1}
    opt = make_optimizer(model, hp, "split")
    by_decay = {g["weight_decay"]: {id(p) for p in g["params"]}
                for g in opt.param_groups}
    assert id(model.matrix) in by_decay[0.1]
    assert id(model.bias) in by_decay[0.0]


@pytest.mark.parametrize("fn,args", [
    (domain_alpha, dict(mode="unknown", step=0, total_steps=1,
                        epoch=0, total_epochs=1)),
    (make_optimizer, None),
])
def test_unknown_training_semantics_are_rejected(fn, args):
    if fn is make_optimizer:
        with pytest.raises(ValueError, match="weight_decay_scope"):
            fn(_Tiny(), {"lr": 1e-4, "weight_decay": 0.1}, "unknown")
    else:
        with pytest.raises(ValueError, match="domain_training"):
            fn(**args)


class _Recorder(nn.Module):
    """Small adversarial model that records alpha without depending on MAET."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.dom = nn.Linear(2, 2)
        self.alphas = []

    def forward(self, eeg=None, eye=None, alpha=0.0):
        self.alphas.append(float(alpha))
        h = self.fc(eeg)
        return h, self.dom(h), None


def test_selected_short_run_preserves_original_domain_schedule_horizon():
    model = _Recorder()
    x = torch.randn(8, 2)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    data = {
        "train": (x, x, y),
        "val": (x[:2], x[:2], y[:2]),
        "domain": y,
    }
    cfg = TrainConfig(max_epochs=2, schedule_epochs=10, select_metric="final",
                      lr_schedule="constant", warmup_epochs=0,
                      domain_training="paper_step", device="cpu")
    train_model(model, data, cfg, {"lr": 1e-4, "weight_decay": 0.0},
                batch=4, adversarial=True, n_domains=2)
    # Two batches per epoch. At the start of epoch 2 this must be step 2/20,
    # not step 2/4 as it would be if max_epochs silently compressed the horizon.
    assert model.alphas[2] == pytest.approx(dann_lambda(2, 20))


def test_schedule_horizon_cannot_end_before_training():
    model = _Recorder()
    x = torch.randn(4, 2)
    y = torch.tensor([0, 1, 0, 1])
    data = {"train": (x, x, y), "val": (x[:2], x[:2], y[:2]), "domain": y}
    cfg = TrainConfig(max_epochs=3, schedule_epochs=2, select_metric="final",
                      device="cpu")
    with pytest.raises(ValueError, match="schedule_epochs"):
        train_model(model, data, cfg, {"lr": 1e-4, "weight_decay": 0.0},
                    batch=4, adversarial=True, n_domains=2)
