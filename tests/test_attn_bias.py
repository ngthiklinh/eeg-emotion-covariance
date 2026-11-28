"""RGNN's spatial prior as an additive attention bias.

``softmax(QK^T/sqrt(d) + gamma * B)``. gamma is learnable and starts at 1, so
the run begins with the prior active and the model is free to switch it off.
That makes the learned gamma the measurement rather than a hyper-parameter:
if it decays to zero, the geometry was not worth using.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from seedvii.models import Vaswani2017Encoder


def _bias(n=62, decay=6.0):
    """A structured, sparse bias like the real montage adjacency: near indices
    strongly connected, distant ones near zero.

    A near-UNIFORM matrix would be the wrong fixture. Softmax is invariant to
    adding a constant to a row, so a bias that is flat across each row is a
    no-op no matter how large gamma is -- see the test below. The real
    adjacency has mean 0.087 with a few strong entries, which is exactly the
    structure that survives the softmax.
    """
    i = np.arange(n)
    a = np.exp(-np.abs(i[:, None] - i[None, :]) / decay).astype(np.float32)
    B = np.zeros((n + 1, n + 1), dtype=np.float32)
    B[1:, 1:] = a
    return torch.from_numpy(B)


def test_gamma_zero_reproduces_the_unbiased_model_exactly():
    """The invariant that makes this arm safe: it is a strict superset of the
    baseline, so it cannot lose except through optimisation noise. gamma also
    INITIALISES at zero, so a run starts here."""
    x = torch.randn(4, 310)
    torch.manual_seed(0)
    biased = Vaswani2017Encoder(attn_bias=_bias(), drop_rate=0.0).eval()
    torch.manual_seed(0)
    plain = Vaswani2017Encoder(drop_rate=0.0).eval()
    with torch.no_grad():
        biased.attn_gamma.zero_()
        assert torch.allclose(biased(x)[0], plain(x)[0], atol=1e-5)


def test_a_nonzero_gamma_changes_the_channel_representations():
    """Where the prior actually acts. Asserting on the final logits instead
    would fail for a reason that is not a bug: the readout is the class token,
    whose bias row is zero, so at initialisation the prior reaches it only
    faintly (3.6e-5) while the channel tokens move by 6.0e-2."""
    x = torch.randn(4, 310)
    torch.manual_seed(0)
    m = Vaswani2017Encoder(attn_bias=_bias(), drop_rate=0.0).eval()

    def channels(gamma):
        with torch.no_grad():
            m.attn_gamma.fill_(gamma)
            t = x.reshape(4, 5, -1).transpose(1, 2)
            h = m.proj(t) * m.embed_scale
            h = torch.cat([m.cls.expand(4, -1, -1), h], dim=1) + m.pe[:, :63]
            for i, blk in enumerate(m.blocks):
                bias = m.attn_gamma[i] * m.attn_bias
                h = blk["n1"](h + blk["attn"](h, relative_position_bias=bias))
                h = blk["n2"](h + blk["mlp"](h))
            return h[:, 1:].clone()

    off, on = channels(0.0), channels(5.0)
    assert (on - off).abs().max() > 1e-3, "the prior never reached attention"


def test_gamma_is_learnable_and_receives_gradient():
    m = Vaswani2017Encoder(attn_bias=_bias())
    assert m.attn_gamma.requires_grad
    m(torch.randn(4, 310))[0].sum().backward()
    assert torch.isfinite(m.attn_gamma.grad).all()
    assert (m.attn_gamma.grad != 0).any()


def test_one_gamma_per_layer_initialised_off():
    """Zero, not one. Measured at initialisation, attention logits have sd
    7.1e-3 against the adjacency's 2.5e-1: gamma=1 would replace data-driven
    attention with a fixed graph rather than blending the two."""
    m = Vaswani2017Encoder(attn_bias=_bias(), depth=4)
    assert m.attn_gamma.shape == (4,)
    assert torch.allclose(m.attn_gamma, torch.zeros(4))


def test_the_bias_itself_is_not_trained():
    """B encodes fixed anatomy. Learning it would turn a stated prior into a
    free parameter and the measurement would no longer mean anything."""
    m = Vaswani2017Encoder(attn_bias=_bias())
    names = {n for n, _ in m.named_parameters()}
    assert "attn_bias" not in names
    assert "attn_gamma" in names


def test_a_wrongly_shaped_bias_is_refused():
    with pytest.raises(ValueError, match=r"\(63, 63\)"):
        Vaswani2017Encoder(attn_bias=torch.zeros(62, 62))


def test_the_unbiased_model_is_untouched():
    m = Vaswani2017Encoder()
    assert m.attn_gamma is None
    assert m(torch.randn(2, 310))[0].shape == (2, 7)


def test_gamma_is_excluded_from_weight_decay():
    """A decayed gamma would drift to zero for a reason unrelated to whether
    the prior helps, which is exactly the quantity being measured."""
    m = Vaswani2017Encoder(attn_bias=_bias())
    assert "attn_gamma" in m.no_weight_decay()


def test_a_row_constant_bias_is_a_no_op():
    """Softmax is shift-invariant within a row, so a bias that does not VARY
    across a row changes nothing however large gamma grows. This is why the
    adjacency has to be sparse to be worth anything, and why a near-uniform
    one would look like a broken feature."""
    x = torch.randn(4, 310)
    flat = torch.full((63, 63), 0.5)
    flat[0, :] = 0.0
    flat[:, 0] = 0.0
    torch.manual_seed(0)
    m = Vaswani2017Encoder(attn_bias=flat, drop_rate=0.0).eval()
    with torch.no_grad():
        a = m(x)[0].clone()
        m.attn_gamma.fill_(20.0)
        b = m(x)[0]
    assert torch.allclose(a, b, atol=1e-4), (
        "a row-constant bias changed the output; softmax invariance is broken")


def test_the_real_adjacency_is_far_from_row_constant():
    """Guards the premise of the whole arm against a mis-calibrated delta: if
    delta made every edge equal, gamma could not do anything."""
    from seedvii.montage import adjacency, positions, Electrode
    ang = np.linspace(-90, 90, 32)
    locs = [Electrode(i + 1, float(t), 0.4, f"E{i+1}") for i, t in enumerate(ang)]
    a = adjacency(positions(locs))
    spread = a.std(axis=1).mean()
    assert spread > 0.05, f"rows are nearly flat (mean sd {spread:.3f})"
