import pytest
import torch

from seedvii.models import build_model
from seedvii.train import TrainConfig, _metrics, confusion

HP = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}


def test_metrics_count_nine_classes():
    true = torch.arange(9).repeat(2)
    m = _metrics(true.clone(), true, n_classes=9)
    assert m["accuracy"] == 1.0 and abs(m["macro_f1"] - 1.0) < 1e-12
    assert len(confusion(true, true, n_classes=9)) == 9


def test_macro_f1_averages_over_all_nine():
    """With 7 as the class count, classes 7 and 8 would be dropped from the mean."""
    true = torch.arange(9)
    pred = true.clone()
    pred[8] = 0
    m9 = _metrics(pred, true, n_classes=9)["macro_f1"]
    m7 = _metrics(pred, true)["macro_f1"]
    assert m9 != m7


def test_seedvii_default_is_seven():
    true = torch.arange(7)
    assert len(confusion(true, true)) == 7
    assert TrainConfig().n_classes == 7


@pytest.mark.parametrize("semantics", ["repo", "paper"])
def test_maet_head_has_nine_outputs(semantics):
    cfg = TrainConfig(maet_semantics=semantics, n_classes=9)
    m = build_model("maet", HP, num_domains=10, arch=cfg.arch("maet"),
                    eeg_dim=150, num_classes=9)
    assert m.head_eeg.out_features == 9 and m.head.out_features == 9
    assert m.head_eye.out_features == 9


def test_linear_probe_has_nine_outputs():
    """Amendment A3 (docs/port/PREREG.md): the linear probe is ported."""
    m = build_model("linear", HP, num_domains=10, eeg_dim=150, num_classes=9)
    assert m.head.out_features == 9 and m.head.in_features == 150


@pytest.mark.parametrize("axis", ["channel", "band"])
def test_transformer_has_nine_outputs(axis):
    """Amendment A4 (docs/port/PREREG.md): the transformer row is ported."""
    m = build_model("transformer", HP, num_domains=10, eeg_dim=150, num_classes=9,
                    arch={**TrainConfig(n_classes=9).arch("transformer"), "token_axis": axis})
    assert m.head.out_features == 9
    out, _ = m(eeg=torch.zeros(2, 150))
    assert out.shape == (2, 9)


def test_other_methods_refuse_nine():
    with pytest.raises(ValueError, match="only MAET, the linear probe and the transformer"):
        build_model("gcnca", HP, num_domains=10, eeg_dim=150, num_classes=9)
