"""Eye-gated channel attention: the eye decides which electrodes to trust.

The architectural claim is narrow and each test pins one part of it:

* EEG is the only path to the classifier in 'gate' mode; the eye acts solely
  by weighting electrode tokens, per sample.
* Every eye mode begins as the EEG-only model -- same backbone weights, same
  random stream -- so any difference between modes is learned, not inherited.
* The gate is live and per-electrode: muting an electrode makes its data
  irrelevant.
* Combinations that would record one thing and measure another are refused.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from seedvii.config import EEG_DIM, EYE_DIM  # noqa: E402
from seedvii.models import (ARCH_DEFAULTS, EYE_MODES, Vaswani2017Encoder,  # noqa: E402
                            build_model, check_eye_modality)
from seedvii.runner import Job  # noqa: E402

HP = {"embed_dim": 32}


def _model(mode, seed=0, **kw):
    torch.manual_seed(seed)
    return Vaswani2017Encoder(embed_dim=32, depth=2, num_heads=4,
                              eye_mode=mode, **kw).eval()


def _batch(n=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, EEG_DIM, generator=g), torch.randn(n, EYE_DIM, generator=g)


# --------------------------------------------------------------------------- #
#  Every mode starts as the EEG-only model
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mode", ["late", "gate"])
def test_every_eye_mode_starts_exactly_as_the_eeg_only_model(mode):
    eeg, eye = _batch()
    base = _model("none")(eeg)[0]
    got = _model(mode)(eeg, eye)[0]
    assert torch.allclose(base, got, atol=1e-6)


@pytest.mark.parametrize("mode", ["late", "gate"])
def test_adding_an_eye_mode_does_not_change_the_backbone_or_the_rng_stream(mode):
    """Same seed must mean same backbone weights and the same random numbers
    afterwards -- so the training loop shuffles data identically across modes."""
    a = _model("none")
    after_a = torch.rand(3)
    b = _model(mode)
    after_b = torch.rand(3)
    sa, sb = a.state_dict(), b.state_dict()
    for k, v in sa.items():
        assert torch.equal(v, sb[k]), k
    assert torch.equal(after_a, after_b)


def test_without_eye_data_the_gate_is_the_identity():
    """A step with the eye dropped must be exactly the EEG-only computation."""
    eeg, _ = _batch()
    m = _model("gate")
    with torch.no_grad():
        m.eye_net[-1].weight.normal_()
    assert torch.allclose(m(eeg, None)[0], _model("none")(eeg)[0], atol=1e-6)
    assert m.last_gate is None


# --------------------------------------------------------------------------- #
#  The gate is live, per sample and per electrode
# --------------------------------------------------------------------------- #

def _live(mode="gate", seed=0):
    m = _model(mode, seed)
    with torch.no_grad():
        m.eye_net[-1].weight.normal_(std=0.5)
    return m


def test_once_trained_the_gate_depends_on_the_eye():
    """Checked at the gate, not at the logits. An UNTRAINED backbone at MAET's
    std-0.02 init barely passes channel content to the cls readout -- its cls
    state is mostly its position code -- so a 15% change in the gates moved the
    logits only in the fourth decimal. That is a fact about untrained
    attention, not about the gate; the gate's grip on the output is tested
    separately below."""
    eeg, eye = _batch()
    m = _live()
    m(eeg, eye)
    g1 = m.last_gate.clone()
    m(eeg, eye + 1.0)
    assert not torch.allclose(g1, m.last_gate, atol=1e-3)


def test_the_gate_is_per_sample():
    eeg, eye = _batch(2)
    eeg = eeg[:1].repeat(2, 1)                       # same EEG, different eye
    m = _live()
    m(eeg, eye)
    assert m.last_gate.shape == (2, 62)
    assert not torch.allclose(m.last_gate[0], m.last_gate[1], atol=1e-3)


def test_a_large_change_in_the_gate_reaches_the_output():
    """The other half of the claim: what the gate does, the classifier sees.
    Muting half the electrodes must change the prediction."""
    eeg, eye = _batch(4)
    m = _model("gate")
    base = m(eeg, eye)[0]                             # gate = 1 everywhere
    with torch.no_grad():
        m.eye_net[-1].bias[::2] = -40.0               # mute every other electrode
    assert not torch.allclose(m(eeg, eye)[0], base, atol=1e-5)


def test_the_gate_stays_between_mute_and_double():
    eeg, eye = _batch()
    m = _model("gate")
    with torch.no_grad():
        m.eye_net[-1].bias.fill_(50.0)
    m(eeg, eye)
    assert float(m.last_gate.max()) <= 2.0 and float(m.last_gate.min()) > 0.0


def test_a_muted_electrode_carries_no_information():
    """The mechanism the claim rests on: when the eye branch mutes electrode k,
    whatever electrode k recorded no longer reaches the output."""
    k = 17
    eeg, eye = _batch(4)
    m = _model("gate")
    with torch.no_grad():
        m.eye_net[-1].bias.fill_(0.0)
        m.eye_net[-1].bias[k] = -40.0                 # 1 + tanh(-40) ~ 0
    base = m(eeg, eye)[0]
    poked = eeg.clone()
    idx = [b * 62 + k for b in range(5)]             # band-major: all 5 bands of k
    poked[:, idx] += 25.0
    assert torch.allclose(m(poked, eye)[0], base, atol=1e-4)
    other = eeg.clone()
    other[:, [b * 62 + 3 for b in range(5)]] += 25.0  # an unmuted electrode
    assert not torch.allclose(m(other, eye)[0], base, atol=1e-4)


def test_late_mode_adds_the_eye_at_the_readout_only():
    eeg, eye = _batch()
    m = _live("late")
    assert not torch.allclose(m(eeg, eye)[0], m(eeg, eye + 1.0)[0], atol=1e-4)
    assert m.last_gate is None


# --------------------------------------------------------------------------- #
#  Refusals
# --------------------------------------------------------------------------- #

def test_gate_needs_electrode_tokens():
    with pytest.raises(ValueError, match="token_axis='channel'"):
        Vaswani2017Encoder(embed_dim=32, token_axis="band", eye_mode="gate")


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="eye_mode"):
        Vaswani2017Encoder(embed_dim=32, eye_mode="cross")


def test_the_eeg_primary_model_refuses_to_run_without_eeg():
    with pytest.raises(ValueError, match="EEG-primary"):
        _model("gate")(None, torch.zeros(2, EYE_DIM))


def test_maet_is_refused_an_eye_mode():
    with pytest.raises(ValueError, match="channel-token"):
        build_model("maet", HP, 2, arch=dict(ARCH_DEFAULTS, eye_mode="gate"))


def test_the_builder_reaches_the_eye_branch():
    m = build_model("vaswani", HP, 2, arch=dict(ARCH_DEFAULTS, eye_mode="gate"))
    assert m.eye_mode == "gate" and m.eye_net is not None


@pytest.mark.parametrize("combo,msg", [
    (("vaswani", "both", "none", 0.0), "ignore it"),
    (("vaswani", "eeg", "gate", 0.0), "needs --modality both"),
    (("vaswani", "both", "gate", 0.3), "modality-dropout"),
    (("vaswani", "eye", "none", 0.0), "no eye-only path"),
    (("maet", "both", "gate", 0.0), "channel-token"),
])
def test_combinations_that_would_mismeasure_are_refused(combo, msg):
    with pytest.raises(ValueError, match=msg):
        check_eye_modality(*combo)


@pytest.mark.parametrize("combo", [
    ("vaswani", "eeg", "none", 0.0),
    ("vaswani", "both", "late", 0.0),
    ("vaswani", "both", "gate", 0.0),
    ("maet", "both", "none", 0.3),
])
def test_legitimate_combinations_pass(combo):
    check_eye_modality(*combo)


# --------------------------------------------------------------------------- #
#  job_id
# --------------------------------------------------------------------------- #

def test_the_eye_mode_is_part_of_the_job_id():
    base = Job("S3", 0, 0, "vaswani", 0, "per_session", "eeg")
    gate = Job("S3", 0, 0, "vaswani", 0, "per_session", "both", eye_mode="gate")
    late = Job("S3", 0, 0, "vaswani", 0, "per_session", "both", eye_mode="late")
    assert "|em" not in base.id("k")
    assert "|emgate" in gate.id("k") and "|emlate" in late.id("k")
    assert gate.id("k") != late.id("k")


def test_the_modes_are_exactly_these():
    assert EYE_MODES == ("none", "late", "gate")
