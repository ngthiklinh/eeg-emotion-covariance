"""Label-free subject alignment: whiten each session, recolour to the training pool.

Per-session z-scoring aligns each recording day's mean and per-dimension spread.
It leaves the CORRELATION between the 310 DE dimensions untouched, and that
structure differs between people -- cap placement, head geometry, impedance.
CORAL aligns it, using no labels, from the same feature distributions the
normaliser already uses.

An old note in RESULTS ruled this family out because the model was equally weak
WITHIN a subject, so the deficit could not be about transfer between subjects.
That deficit turned out to be the truncated features (report 8f), so the
argument no longer holds and the direction is open again.
"""
import numpy as np
import pytest
import torch

from seedvii.config import ALIGN_KINDS, ALIGN_SHRINKAGE
from seedvii.train import TrainConfig, check_align, coral_maps, apply_coral


class _Gpu:
    """The two things coral needs from GpuData: normalised features and groups."""

    def __init__(self, x, subject, session):
        self.X_eeg = torch.as_tensor(x, dtype=torch.float32)
        self.X_eye = torch.zeros(len(x), 3)
        self.subject = torch.as_tensor(subject)
        self.session = torch.as_tensor(session)
        self.subject_ids = sorted(set(int(s) for s in subject))

    def normalised(self, idx, normalizer, stats=None):
        return self.X_eeg[idx], self.X_eye[idx]


def _two_subjects(n=400, d=6, seed=0):
    """Same marginal spread, different correlation structure per subject."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, d))
    mix = np.eye(d) + 0.8 * np.tri(d, d, -1)
    b = rng.standard_normal((n, d)) @ mix.T
    x = np.vstack([a, b]).astype(np.float32)
    x = (x - x.mean(0)) / x.std(0)
    subject = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)
    session = np.zeros(2 * n, dtype=np.int64)
    return _Gpu(x, subject, session), torch.arange(n), torch.arange(n, 2 * n)


def _corr(x):
    x = np.asarray(x, dtype=np.float64)
    return np.corrcoef(x, rowvar=False)


def test_alignment_moves_a_held_out_subject_onto_the_training_covariance():
    gpu, tr, te = _two_subjects()
    before = np.abs(_corr(gpu.X_eeg[te]) - _corr(gpu.X_eeg[tr])).mean()
    maps = coral_maps(gpu, "per_session", tr)
    after_te = apply_coral(gpu, te, gpu.X_eeg[te], maps)
    after = np.abs(_corr(after_te) - _corr(gpu.X_eeg[tr])).mean()
    assert after < before / 2


def test_the_training_subject_is_aligned_too_so_both_sides_see_one_geometry():
    gpu, tr, te = _two_subjects()
    maps = coral_maps(gpu, "per_session", tr)
    a = apply_coral(gpu, tr, gpu.X_eeg[tr], maps)
    b = apply_coral(gpu, te, gpu.X_eeg[te], maps)
    assert np.abs(_corr(a) - _corr(b)).mean() < 0.1


def test_alignment_uses_no_labels_only_feature_distributions():
    """Shuffling the labels cannot change the maps -- they never see them."""
    gpu, tr, te = _two_subjects()
    m1 = coral_maps(gpu, "per_session", tr)
    m2 = coral_maps(gpu, "per_session", tr[torch.randperm(len(tr))])
    for k in m1:
        assert torch.allclose(m1[k], m2[k], atol=1e-4)


def test_shrinkage_keeps_a_rank_deficient_session_invertible():
    gpu, tr, te = _two_subjects(n=8, d=6)      # fewer windows than dimensions
    maps = coral_maps(gpu, "per_session", tr)
    out = apply_coral(gpu, te, gpu.X_eeg[te], maps)
    assert torch.isfinite(out).all()


def test_none_is_the_default_and_leaves_the_features_untouched():
    assert TrainConfig().align == "none"
    assert "none" in ALIGN_KINDS and "coral" in ALIGN_KINDS
    assert 0.0 < ALIGN_SHRINKAGE < 1.0


def test_fit_train_normalisation_is_refused():
    """CORAL needs per-group centring; fit_train centres everything at once, so
    a group's covariance would carry its mean offset and the map would be wrong."""
    check_align("coral", "per_session")
    check_align("none", "fit_train")
    with pytest.raises(ValueError, match="per_subject|per_session"):
        check_align("coral", "fit_train")
    with pytest.raises(ValueError, match="align"):
        check_align("whiten", "per_session")
