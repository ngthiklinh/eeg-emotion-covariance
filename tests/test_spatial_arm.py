"""Does the scalp-geometry prior actually reach the model from the CLI?

test_attn_bias.py proves the encoder uses a bias correctly once it is handed
one.  It cannot prove anything hands one over -- and for a long time nothing
did: the ``vaswani`` builder never passed ``attn_bias``, so the argument stayed
at None and the whole prior was unreachable from ``python -m seedvii.runner``.
Every test here is about the wiring, not the mechanism.
"""
import math

import pytest

from seedvii.models import ARCH_DEFAULTS, build_model
from seedvii.runner import Job

HP = {"embed_dim": 32}


@pytest.fixture
def locs62(tmp_path):
    """A full 62-electrode montage: the bias must be (62 + cls)^2 to fit."""
    p = tmp_path / "channel_62_pos.locs"
    p.write_text("".join(
        f"{i + 1} {(i * 37) % 360 - 180:g} {0.1 + 0.4 * (i % 5) / 4:g} E{i + 1}\n"
        for i in range(62)))
    return str(p)


def _arch(**kw):
    return dict(ARCH_DEFAULTS, **kw)


# --------------------------------------------------------------------------- #
#  The prior reaches the model
# --------------------------------------------------------------------------- #

def test_the_default_build_carries_no_prior():
    model = build_model("vaswani", HP, 2)
    assert model.attn_bias is None
    assert model.attn_gamma is None


def test_the_prior_reaches_the_encoder(locs62):
    model = build_model("vaswani", HP, 2,
                        arch=_arch(spatial_prior="rgnn", montage_path=locs62))
    assert model.attn_bias is not None
    assert tuple(model.attn_bias.shape) == (63, 63)
    # Starts as the unbiased model and has to learn to switch the prior on.
    assert model.attn_gamma is not None
    assert float(model.attn_gamma.detach().abs().max()) == 0.0


def test_delta_changes_the_prior_that_is_built(locs62):
    tight = build_model("vaswani", HP, 2,
                        arch=_arch(spatial_prior="rgnn", montage_path=locs62,
                                   spatial_delta=0.01))
    loose = build_model("vaswani", HP, 2,
                        arch=_arch(spatial_prior="rgnn", montage_path=locs62,
                                   spatial_delta=0.5))
    assert float(tight.attn_bias.sum()) < float(loose.attn_bias.sum())


def test_the_adversarial_variant_gets_the_prior_too(locs62):
    model = build_model("vaswani_at", HP, 3, adversarial=True,
                        arch=_arch(spatial_prior="rgnn", montage_path=locs62))
    assert model.attn_bias is not None


# --------------------------------------------------------------------------- #
#  Refusals, so a flag can never be accepted and quietly ignored
# --------------------------------------------------------------------------- #

def test_maet_refuses_the_spatial_arm(locs62):
    """MAET maps (B, 310) -> (B, v, d_e): the 62 electrodes are gone after the
    first Linear, so there is no spatial axis to bias.  Accepting the flag would
    record a distinct job_id while measuring the default."""
    with pytest.raises(ValueError, match="channel token axis"):
        build_model("maet", HP, 2,
                    arch=_arch(spatial_prior="rgnn", montage_path=locs62))


def test_a_prior_without_a_montage_is_refused():
    with pytest.raises(ValueError, match="montage_path"):
        build_model("vaswani", HP, 2, arch=_arch(spatial_prior="rgnn"))


def test_an_unknown_prior_is_refused(locs62):
    with pytest.raises(ValueError, match="spatial_prior"):
        build_model("vaswani", HP, 2,
                    arch=_arch(spatial_prior="dgcnn", montage_path=locs62))


def test_the_band_axis_refuses_a_channel_shaped_prior(locs62):
    """'band' makes 5 tokens of 62 channels, so a 63x63 scalp prior does not
    describe that attention matrix at all.  The encoder's shape check must fire
    rather than let the two disagree silently."""
    with pytest.raises(ValueError, match="attn_bias must be"):
        build_model("vaswani", HP, 2,
                    arch=_arch(spatial_prior="rgnn", montage_path=locs62,
                               token_axis="band"))


def test_the_fusion_arms_are_still_refused_on_the_unimodal_encoder():
    """Splitting the guard into two families must not weaken the old one."""
    with pytest.raises(ValueError, match="fusion or multimodal readout"):
        build_model("vaswani", HP, 2, arch=_arch(fusion_readout="pooled"))


# --------------------------------------------------------------------------- #
#  The setting is visible in the id, so resume cannot collide
# --------------------------------------------------------------------------- #

def _id(**kw):
    return Job("S3", 0, 0, "vaswani", 0, "per_session", "eeg", **kw).id("S3_s01_-")


def test_the_default_id_is_unchanged():
    assert "|sp" not in _id() and "|ta" not in _id()


def test_the_prior_is_part_of_the_job_id():
    """Without this, a prior run resumed into a no-prior directory matches every
    existing id, is skipped as done, and returns the old numbers."""
    assert "|sprgnn0.06" in _id(spatial_prior="rgnn")
    assert _id(spatial_prior="rgnn") != _id()


def test_delta_is_part_of_the_job_id():
    assert _id(spatial_prior="rgnn", spatial_delta=0.2) != _id(spatial_prior="rgnn")


def test_the_token_axis_is_part_of_the_job_id():
    assert "|taband" in _id(token_axis="band")
    assert _id(token_axis="band") != _id()


# --------------------------------------------------------------------------- #
#  CLI -> Job -> TrainConfig
# --------------------------------------------------------------------------- #

def test_config_for_job_derives_the_montage_path_from_the_data_dir():
    from types import SimpleNamespace

    from seedvii.runner import config_for_job

    args = SimpleNamespace(max_epochs=7, schedule_epochs=None, patience=3,
                           select_metric="accuracy", data_dir="/data/seedvii")
    job = Job("S3", 0, 0, "vaswani", 0, "per_session", "eeg",
              spatial_prior="rgnn")
    cfg = config_for_job(job, args, device="cpu")
    assert cfg.montage_path == "/data/seedvii/channel_62_pos.locs"
    assert cfg.arch()["spatial_prior"] == "rgnn"


def test_no_montage_path_is_carried_when_no_prior_is_requested():
    """A stray path would trip build_model's spatial guard on every MAET run."""
    from types import SimpleNamespace

    from seedvii.runner import config_for_job

    args = SimpleNamespace(max_epochs=7, schedule_epochs=None, patience=3,
                           select_metric="accuracy", data_dir="/data/seedvii")
    cfg = config_for_job(Job("S3", 0, 0, "maet", 0, "per_session", "eeg"),
                         args, device="cpu")
    assert cfg.arch()["montage_path"] is None
    assert cfg.arch()["spatial_prior"] is None
