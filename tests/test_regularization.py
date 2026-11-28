"""Regularization, which the architecture supports and nothing ever switched on.

Across every cross-subject run so far -- maet 27.82 %, maet_at 28.61 % -- the
inner-validation peak lands at ``best_epoch`` median 7 of 50, with 0 % of jobs
stopping at the cap.  The model fits the training subjects in seven epochs and
then gains nothing for forty-three more.  That is overfitting to the training
subjects, and the official defaults carry no regularization at all:
``drop_rate=0.0``, ``attn_drop_rate=0.0``, ``drop_path_rate=0.0``.

``MAET`` already forwards all three into ``Block`` -> ``Attention``/``Mlp``/
``DropPath``; ``build_model`` just never passed them.  These are run-level
settings rather than grid entries, so sweeping them does not multiply the
18-config grid.
"""

import pytest
import torch

from seedvii.models import build_model
from seedvii.runner import Job

HP = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}


def _drop_path_modules(model):
    from timm.layers import DropPath
    return [m for m in model.modules() if isinstance(m, DropPath)]


def _dropout_probs(model):
    return sorted({m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)})


def test_default_model_has_no_regularization():
    """The baseline runs must stay reproducible, so 0.0 has to remain the default."""
    m = build_model("maet", HP, num_domains=2)
    assert _dropout_probs(m) == [0.0]
    assert not _drop_path_modules(m), "DropPath should be Identity at rate 0"


def test_drop_rate_reaches_the_dropout_layers():
    m = build_model("maet", HP, num_domains=2, drop_rate=0.3)
    assert 0.3 in _dropout_probs(m)


def test_drop_path_rate_creates_stochastic_depth():
    m = build_model("maet", HP, num_domains=2, drop_path_rate=0.2)
    assert _drop_path_modules(m), "no DropPath modules were created"


def test_regularization_actually_perturbs_the_forward_pass():
    """The load-bearing check: a rate that reaches the model but never fires would
    look configured while changing nothing."""
    torch.manual_seed(0)
    m = build_model("maet", HP, num_domains=2, drop_rate=0.5, drop_path_rate=0.5)
    x = torch.randn(16, 310)

    # This port always returns (logits, domain_logits); the official returns a
    # bare tensor when there is no domain head. train.py relies on the tuple.
    m.train()
    a, b = m(eeg=x)[0], m(eeg=x)[0]
    assert not torch.allclose(a, b), "train mode is deterministic; dropout is inert"

    m.eval()
    c, d = m(eeg=x)[0], m(eeg=x)[0]
    assert torch.allclose(c, d), "eval mode must be deterministic"


def test_unregularized_forward_is_deterministic_in_train_mode():
    """Complement: at rate 0 there is nothing stochastic to begin with."""
    torch.manual_seed(0)
    m = build_model("maet", HP, num_domains=2)
    x = torch.randn(16, 310)
    m.train()
    assert torch.allclose(m(eeg=x)[0], m(eeg=x)[0])


def test_job_id_unchanged_without_regularization():
    """Otherwise every unregularized row on disk would be orphaned."""
    jid = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg").id("k")
    assert "|d" not in jid.rsplit("|", 1)[-1]


def test_job_id_separates_regularization_settings():
    a = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg")
    b = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", drop_rate=0.3)
    c = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", drop_rate=0.3, drop_path_rate=0.1)
    assert len({a.id("k"), b.id("k"), c.id("k")}) == 3


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_out_of_range_rates_are_rejected(bad):
    with pytest.raises(ValueError, match="drop"):
        build_model("maet", HP, num_domains=2, drop_rate=bad)


@pytest.mark.parametrize("method", ["transformer", "gcnca"])
def test_baselines_do_not_silently_ignore_regularization(method):
    """job_id records the drop rates, so rows look distinct and resume treats them
    as new work -- while the builder discarded them and measured the default. The
    same shape of bug as eye_dims on the wrong call and drop rates never reaching
    TrainConfig; this is its third appearance."""
    m = build_model(method, HP, num_domains=2, drop_rate=0.3)
    assert 0.3 in _dropout_probs(m), f"{method} discarded drop_rate"


@pytest.mark.parametrize("method", ["transformer", "gcnca"])
def test_baselines_reject_a_rate_they_cannot_honour(method):
    """Neither baseline has a stochastic-depth path. Better to refuse than to
    accept the flag and quietly ignore it."""
    with pytest.raises(ValueError, match="drop_path"):
        build_model(method, HP, num_domains=2, drop_path_rate=0.2)
