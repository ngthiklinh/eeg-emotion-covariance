"""PREREG A9, Part 1: per_session_trainclips fits on training clips only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seedvii.config import EEG_DIM, EYE_DIM, NORMALIZERS
from seedvii.train import GpuData, fold_norm_stats


class _DS:
    """Two subjects x two sessions, clips 1-4; clip 4 is far off scale."""

    def __init__(self):
        rng = np.random.default_rng(0)
        n = 40
        X_eeg, X_eye, subject, session, clip = [], [], [], [], []
        for s in (1, 2):
            for k in (0, 1):
                for c in (1, 2, 3, 4):
                    shift = 10.0 * (s + k) + (1000.0 if c == 4 else 0.0)
                    X_eeg.append(rng.normal(shift, 1.0 + k, (n, EEG_DIM)))
                    X_eye.append(rng.normal(shift, 1.0 + k, (n, EYE_DIM)))
                    subject.append(np.full(n, s))
                    session.append(np.full(n, k))
                    clip.append(np.full(n, c))
        self.X_eeg = np.vstack(X_eeg).astype(np.float32)
        self.X_eye = np.vstack(X_eye).astype(np.float32)
        self.subject = np.concatenate(subject).astype(np.int64)
        self.session = np.concatenate(session).astype(np.int64)
        self.clip_id = np.concatenate(clip).astype(np.int64)
        self.y = np.zeros(len(self.subject), dtype=np.int64)
        self.subject_ids = [1, 2]


def test_registered_as_a_normalizer():
    assert "per_session_trainclips" in NORMALIZERS


def test_all_clips_reproduces_per_session_exactly():
    gpu = GpuData(_DS(), device="cpu")
    idx = torch.arange(len(gpu.y))
    fold = SimpleNamespace(train_clips=[1, 2, 3, 4])
    stats = fold_norm_stats(gpu, "per_session_trainclips", idx, fold)
    a, ay = gpu.normalised(idx, "per_session")
    b, by = gpu.normalised(idx, "per_session_trainclips", stats)
    assert torch.equal(a, b) and torch.equal(ay, by)


def test_withheld_clip_reaches_no_statistic():
    """Moving clip 4's values must not change how clips 1-3 are scaled."""
    ds = _DS()
    gpu = GpuData(ds, device="cpu")
    ds2 = _DS()
    ds2.X_eeg[ds2.clip_id == 4] *= -7.0
    gpu2 = GpuData(ds2, device="cpu")
    fold = SimpleNamespace(train_clips=[1, 2, 3])
    idx = torch.arange(len(gpu.y))
    out1, _ = gpu.normalised(idx, "per_session_trainclips",
                             fold_norm_stats(gpu, "per_session_trainclips", idx, fold))
    out2, _ = gpu2.normalised(idx, "per_session_trainclips",
                              fold_norm_stats(gpu2, "per_session_trainclips", idx, fold))
    keep = torch.from_numpy(ds.clip_id != 4)
    assert torch.equal(out1[keep], out2[keep])


def test_training_clips_are_centred_per_session():
    gpu = GpuData(_DS(), device="cpu")
    idx = torch.arange(len(gpu.y))
    fold = SimpleNamespace(train_clips=[1, 2, 3])
    out, _ = gpu.normalised(idx, "per_session_trainclips",
                            fold_norm_stats(gpu, "per_session_trainclips", idx, fold))
    for s in (1, 2):
        for k in (0, 1):
            m = (gpu.subject == s) & (gpu.session == k) & (gpu.clip_id != 4)
            assert abs(float(out[m].mean())) < 1e-3


def test_needs_the_fold_statistics():
    gpu = GpuData(_DS(), device="cpu")
    with pytest.raises(ValueError, match="needs the fold"):
        gpu.normalised(torch.arange(4), "per_session_trainclips")


def test_other_normalizers_get_what_they_had():
    gpu = GpuData(_DS(), device="cpu")
    idx = torch.arange(len(gpu.y))
    fold = SimpleNamespace(train_clips=[1])
    assert fold_norm_stats(gpu, "per_session", idx, fold) is None
    assert len(fold_norm_stats(gpu, "fit_train", idx, fold)) == 4
