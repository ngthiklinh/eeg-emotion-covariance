"""A feature wider than DE's 310 reaches the model instead of tripping an assert.

The covariance representation is 9,765 numbers -- five band views of 1,953 --
where DE is 310, five views of 62. Everything downstream is already written in
terms of views, so the only things that hard-coded 310 were the loader's assert
and build_model's default.
"""
import numpy as np
import pytest
import torch

from seedvii.config import EEG_DIM, V_VIEWS
from seedvii.models import build_model


COV_DIM = 5 * 1953


def test_maet_accepts_a_wider_eeg_input():
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    net = build_model("maet", hp, 16, eeg_dim=COV_DIM)
    logits = net(eeg=torch.randn(4, COV_DIM))[0]
    assert logits.shape == (4, 7)


def test_the_default_is_still_de():
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    net = build_model("maet", hp, 16)
    logits = net(eeg=torch.randn(4, EEG_DIM))[0]
    assert logits.shape == (4, 7)


#: The transformer needs its band axis for this width; see the test below it.
WIDE_ARCH = {"transformer": {"token_axis": "band"}}


@pytest.mark.parametrize("method", ["maet", "maet_at", "transformer", "gcnca", "linear"])
def test_every_eeg_method_takes_the_width_it_is_given(method):
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    net = build_model(method, hp, 16, adversarial=method.endswith("_at"),
                      eeg_dim=COV_DIM, arch=WIDE_ARCH.get(method))
    out = net(eeg=torch.randn(4, COV_DIM))
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape == (4, 7)


def test_the_transformer_refuses_this_width_on_the_channel_axis():
    """This test used to assert the opposite -- that the transformer simply
    took the width -- and it was true only in the sense that the constructor
    returned. In a real run the channel axis turns 9,765 numbers into 1,953
    tokens, and every one of 180 jobs died asking for 14.57 GiB in a single
    allocation. Constructing is not accepting."""
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    with pytest.raises(ValueError, match="tokens"):
        build_model("transformer", hp, 16, eeg_dim=COV_DIM)


def test_a_width_that_is_not_five_views_is_refused():
    """MAET reads the EEG as V_VIEWS band views; a width that does not divide
    would silently drop or duplicate a view's worth of numbers."""
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    with pytest.raises(ValueError, match=str(V_VIEWS)):
        build_model("maet", hp, 16, eeg_dim=311)


def test_the_loader_accepts_a_wide_feature_and_rejects_a_ragged_one():
    from seedvii.data import check_eeg_width
    check_eeg_width(EEG_DIM)
    check_eeg_width(COV_DIM)
    with pytest.raises(AssertionError, match="views"):
        check_eeg_width(311)
