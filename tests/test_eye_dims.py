"""Ablating the pupil dimensions of the eye feature vector.

Eye-only cross-subject S3 reaches 44.02 % from 33 dimensions, beating EEG-only's
27.82 % from 310.  Two explanations survive that observation:

* the pupil PCA luminance correction leaks -- it is fitted per clip across *all*
  subjects, including the held-out one (paper section VI-4), or
* eye kinematics genuinely generalise across people better than EEG does.

Table II says only dims 1-12 (pupil diameter L/R) are PCA-corrected; 13-33 are
fixation, dispersion, saccade and blink statistics computed per subject from
their own tracker.  So zeroing 1-12 separates the two explanations directly.

Zeroed rather than dropped: the model keeps its 33-dim input, so nothing about
the architecture or the embedding changes between arms of the ablation.
"""

import numpy as np
import pytest
import torch

from seedvii.config import EYE_DIM, EYE_DIM_GROUPS, EYE_PUPIL_SLICE
from seedvii.runner import Job
from seedvii.train import GpuData, eye_dim_mask


def test_pupil_slice_matches_table_two():
    """Dims 1-12 one-indexed -> [0, 12) zero-indexed."""
    assert EYE_PUPIL_SLICE == (0, 12)
    assert EYE_DIM == 33


def test_group_names_are_the_three_arms():
    assert set(EYE_DIM_GROUPS) == {"all", "pupil", "nopupil"}


def test_all_keeps_every_dimension():
    assert eye_dim_mask("all").all()
    assert eye_dim_mask("all").shape == (EYE_DIM,)


def test_nopupil_drops_exactly_the_twelve_pupil_dims():
    m = eye_dim_mask("nopupil")
    assert not m[:12].any(), "pupil dims must be off"
    assert m[12:].all(), "kinematic dims must be on"
    assert m.sum() == 21


def test_pupil_keeps_only_the_twelve_pupil_dims():
    m = eye_dim_mask("pupil")
    assert m[:12].all() and not m[12:].any()
    assert m.sum() == 12


def test_unknown_group_is_rejected():
    with pytest.raises(ValueError, match="eye_dims"):
        eye_dim_mask("pupils")


def test_gpudata_zeroes_the_masked_dimensions(synthetic_ds):
    """The ablation has to reach the tensor the model actually reads."""
    g = GpuData(synthetic_ds, device="cpu", eye_dims="nopupil")
    assert torch.count_nonzero(g.X_eye[:, :12]) == 0
    assert torch.count_nonzero(g.X_eye[:, 12:]) > 0
    assert g.X_eye.shape[1] == EYE_DIM, "shape must not change; only content"


def test_gpudata_default_leaves_eye_untouched(synthetic_ds):
    g = GpuData(synthetic_ds, device="cpu")
    assert np.allclose(g.X_eye.cpu().numpy(), synthetic_ds.X_eye)


def test_job_id_unchanged_for_the_default_group():
    """Suffixing unconditionally would orphan every eye row already on disk.

    Asserted on field count rather than an ``|e`` substring: the modality field is
    itself ``|eeg``, so a substring check passes vacuously.
    """
    jid = Job("S3", 0, 0, "maet", 0, "per_subject", "eye").id("k")
    assert jid.count("|") == 6, jid       # cell|seed|fold|method|hp|norm|modality
    assert jid.endswith("|eye"), jid


def test_job_id_separates_the_ablation_arms():
    base = Job("S3", 0, 0, "maet", 0, "per_subject", "eye")
    nop = Job("S3", 0, 0, "maet", 0, "per_subject", "eye", eye_dims="nopupil")
    pup = Job("S3", 0, 0, "maet", 0, "per_subject", "eye", eye_dims="pupil")
    assert len({base.id("k"), nop.id("k"), pup.id("k")}) == 3
    assert nop.id("k").endswith("|enopupil")
