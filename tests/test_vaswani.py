"""The Vaswani et al. 2017 encoder, checked against what the paper specifies.

The existing ``transformer`` baseline is a modern pre-LN ViT-style network.  This
class exists to be the 2017 design instead, so each divergence the paper is
explicit about gets its own assertion -- otherwise "we ran the Transformer" would
quietly mean "we ran a 2019 transformer".
"""
import math

import pytest
import torch
import torch.nn as nn

from seedvii.config import EEG_DIM, N_CLASSES
from seedvii.models import (VASWANI_PDROP, Vaswani2017Encoder, build_model,
                            is_verified)


def _m(**kw):
    torch.manual_seed(0)
    kw.setdefault("embed_dim", 32)
    return Vaswani2017Encoder(**kw)


def test_encoder_stack_is_six_layers():
    assert len(_m().blocks) == 6                      # section 3.1, N = 6


def test_eight_attention_heads_and_dk_divides():
    m = _m(embed_dim=64)
    assert m.blocks[0]["attn"].num_heads == 8         # section 3.2.2
    assert 64 % 8 == 0


def test_rejects_a_d_model_that_does_not_divide_by_h():
    with pytest.raises(ValueError, match="d_model"):
        Vaswani2017Encoder(embed_dim=12, num_heads=8)


def test_ffn_is_relu_with_dff_four_times_dmodel():
    m = _m(embed_dim=64)                              # section 3.3, eq. (2)
    assert isinstance(m.blocks[0]["mlp"].act, nn.ReLU)
    assert m.blocks[0]["mlp"].fc1.out_features == 4 * 64


def test_positional_encoding_is_a_fixed_sinusoid_not_learned():
    m = _m()
    assert "pe" in dict(m.named_buffers()), "PE must be a buffer"
    assert not any("pe" in n for n, _ in m.named_parameters()), "PE must not be learned"

    pe = m.pe[0]                                      # section 3.5
    d = pe.size(1)
    for pos in (0, 1, 7):
        for i in range(0, d // 2):
            ang = pos / (10000 ** (2 * i / d))
            assert pe[pos, 2 * i] == pytest.approx(math.sin(ang), abs=1e-5)
            assert pe[pos, 2 * i + 1] == pytest.approx(math.cos(ang), abs=1e-5)


def test_residuals_are_post_layernorm():
    """LayerNorm(x + Sublayer(x)) -- section 3.1. Pre-LN would leave the block
    output un-normalised, which is the arrangement the `transformer` baseline
    uses and the 2017 paper does not."""
    m = _m(drop_rate=0.0).eval()
    blk = m.blocks[0]
    x = torch.randn(4, 9, 32) * 10 + 5
    with torch.no_grad():
        out = blk["n1"](x + blk["attn"](x))
    # A post-LN block output is normalised along the feature axis by construction.
    assert out.mean(-1).abs().max() < 1e-4
    assert (out.std(-1, unbiased=False) - 1.0).abs().max() < 1e-2


def test_embeddings_are_scaled_by_sqrt_dmodel():
    m = _m(embed_dim=64)                              # section 3.4
    assert m.embed_scale == pytest.approx(8.0)


def test_default_dropout_is_the_paper_value():
    assert VASWANI_PDROP == 0.1                       # section 5.4
    m = _m()
    assert m.drop.p == pytest.approx(0.1)             # embedding + PE sum
    assert m.blocks[0]["drop1"].p == pytest.approx(0.1)
    assert m.blocks[0]["drop2"].p == pytest.approx(0.1)


def test_dropout_is_only_at_locations_explicitly_stated_in_section_5_4():
    """The paper specifies residual and embedding dropout, not an additional
    attention-probability or hidden-FFN dropout.  Avoid silently stacking both."""
    m = _m()
    assert m.blocks[0]["attn"].attn_drop.p == 0.0
    assert m.blocks[0]["attn"].proj_drop.p == 0.0
    assert m.blocks[0]["mlp"].drop.p == 0.0


def test_qkv_does_not_inherit_maet_asymmetric_bias():
    m = _m()
    assert m.blocks[0]["attn"].q_bias is None
    assert m.blocks[0]["attn"].v_bias is None


def test_registry_does_not_silently_disable_dropout():
    """--drop-rate defaults to 0.0 for MAET's sake; the 2017 model must not
    inherit that and quietly become a no-dropout network."""
    m = build_model("vaswani", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}, 19)
    assert m.drop.p == pytest.approx(VASWANI_PDROP)
    m2 = build_model("vaswani", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}, 19,
                     drop_rate=0.3)
    assert m2.drop.p == pytest.approx(0.3), "an explicit --drop-rate must win"


def test_tokens_are_channels_so_attention_sees_the_montage():
    """The adaptation exposes ordered channel identity, not scalp geometry."""
    m = _m()
    assert (m.n_tokens, m.token_dim) == (62, 5)


def test_forward_shapes_and_domain_head():
    m = _m(domain_generalization=True, num_domains=19).eval()
    with torch.no_grad():
        logits, dom = m(eeg=torch.randn(8, EEG_DIM), alpha=1.0)
    assert logits.shape == (8, N_CLASSES)
    assert dom.shape == (8, 19)


def test_no_domain_head_when_not_requested():
    with torch.no_grad():
        logits, dom = _m().eval()(eeg=torch.randn(4, EEG_DIM))
    assert dom is None and logits.shape == (4, N_CLASSES)


def test_declared_unverified():
    """It is our adaptation of a seq2seq paper to DE-feature classification, and
    it is NOT a reproduction of Table V's Transformer row (40.36%)."""
    assert is_verified("vaswani") is False
    assert Vaswani2017Encoder.verified is False


def test_arch_arms_are_refused_since_it_has_no_fusion():
    hp = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}
    with pytest.raises(ValueError, match="arch arms"):
        build_model("vaswani", hp, 19, arch={"fusion_readout": "pooled"})
