"""What each fusion readout can and cannot represent.

The released fusion is a softmax over two scalars, one per modality, then a
weighted sum. Two consequences, and both are measured here rather than
asserted:

  * the gate is ONE NUMBER per modality, so within a sample either EEG or eye
    dominates the whole vector -- no dimension can come from one modality
    while another comes from the other;
  * the combination is additive, so "region A active AND eye doing X" has no
    term to live in.

The trunk is not the problem: multimodal input already runs all 12 tokens
through one unmasked self-attention in every block. The readout is.
"""
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from seedvii.models import Fusion


def _fit(mode, task, d=12, n=1024, steps=400, seed=0):
    torch.manual_seed(seed)
    e, y = torch.randn(n, d), torch.randn(n, d)
    t = task(e, y)
    f = Fusion(d, mode=mode)
    head = nn.Linear(d, 2)
    opt = torch.optim.Adam(list(f.parameters()) + list(head.parameters()), lr=3e-3)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.cross_entropy(head(f(e, y)), t).backward()
        opt.step()
    with torch.no_grad():
        return float((head(f(e, y)).argmax(1) == t).float().mean())


def _additive(e, y):
    return ((e[:, 0] + y[:, 0]) > 0).long()


def _conjunction(e, y):
    """XOR of the two modalities' signs: no weighted sum of the two vectors
    produces it, a product term does."""
    return ((e[:, 0] > 0) ^ (y[:, 0] > 0)).long()


def test_every_mode_handles_an_additive_task():
    """The control. If a mode failed here the conjunction result would say
    nothing about expressivity -- only that the mode is hard to optimise."""
    for mode in Fusion.MODES:
        assert _fit(mode, _additive) > 0.85, mode


def test_the_released_fusion_cannot_represent_a_conjunction():
    """The premise of the whole direction. Not exactly chance -- its gate is
    input-dependent, so it has some multiplicative capacity -- but far short."""
    assert _fit("sum", _conjunction) < 0.80


def test_the_bilinear_term_represents_it():
    assert _fit("bilinear", _conjunction) > 0.90


def test_the_gap_is_the_thing_being_claimed():
    """Stated as one comparison, because that is what the paper would claim."""
    sum_acc = _fit("sum", _conjunction)
    bil_acc = _fit("bilinear", _conjunction)
    assert bil_acc - sum_acc > 0.20, f"sum {sum_acc:.3f} vs bilinear {bil_acc:.3f}"


def test_the_released_mode_stays_the_default():
    """Every existing result was produced with this. A changed default would
    silently reinterpret every row already on disk."""
    f = Fusion(8)
    assert f.mode == "sum"
    assert hasattr(f, "weight") and hasattr(f, "softmax")


def test_gated_weights_sum_to_one_per_dimension():
    """It generalises the released gate rather than replacing it: a constant
    gate is still inside the hypothesis class."""
    f = Fusion(8, mode="gated")
    e, y = torch.randn(5, 8), torch.randn(5, 8)
    g = torch.softmax(f.gate(torch.cat([e, y], -1)).view(5, 2, -1), dim=1)
    assert torch.allclose(g.sum(1), torch.ones(5, 8), atol=1e-6)


def test_every_mode_returns_the_input_dimension():
    for mode in Fusion.MODES:
        assert Fusion(16, mode=mode)(torch.randn(3, 16), torch.randn(3, 16)).shape == (3, 16)


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="fusion mode"):
        Fusion(8, mode="xattn")


def test_norm_still_applies_in_every_mode():
    for mode in Fusion.MODES:
        f = Fusion(8, norm=True, mode=mode)
        assert isinstance(f.norm, nn.LayerNorm)


# --------------------------------------------------------------- plumbing

def test_the_flag_reaches_the_model(  ):
    from dataclasses import replace

    from seedvii.models import build_model
    from seedvii.train import TrainConfig

    hp = {"embed_dim": 32, "lr": 3e-4, "weight_decay": 1e-4}
    for mode in Fusion.MODES:
        cfg = replace(TrainConfig(), fusion_mode=mode)
        assert build_model("maet_at", hp, 19, arch=cfg.arch()).fusion.mode == mode
    assert build_model("maet_at", hp, 19).fusion.mode == "sum"


def test_each_flag_lands_in_its_own_job_field():
    """Job is constructed POSITIONALLY. Inserting a field in the dataclass
    without inserting it in the call shifts every argument after it, silently:
    aux_loss_weight would have become fusion_mode and nothing would have
    raised."""
    from seedvii.runner import enumerate_jobs

    j = enumerate_jobs(cells=["S3"], methods_per_cell={"S3": ["maet_at"]},
                       seeds=[0], normalizers=["per_session"], modality="both",
                       n_folds={("S3", 0): 1}, fusion_mode="bilinear",
                       fusion_norm=True, aux_loss_weight=0.25,
                       modality_dropout=0.3, eye_dims="nopupil")[0]
    assert j.fusion_mode == "bilinear"
    assert j.fusion_norm is True
    assert j.aux_loss_weight == 0.25
    assert j.modality_dropout == 0.3
    assert j.eye_dims == "nopupil"


def test_a_non_default_mode_changes_the_job_id():
    """Without a distinct id, resume would skip the new arm as already done."""
    from seedvii.runner import Job

    kw = dict(cell="S3", seed=0, method="maet_at", hp_pos=0, fold_pos=0,
              normalizer="per_session", modality="both")
    base = Job(**kw)
    arm = Job(**kw, fusion_mode="bilinear")
    assert base.id("f") != arm.id("f")
    assert arm.id("f").endswith("|fmbilinear")


def test_the_row_records_the_mode():
    from seedvii.train import TrainConfig
    assert TrainConfig().arch()["fusion_mode"] == "sum"
