"""per_session_selected fits on the selected windows only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seedvii.config import EEG_DIM, EYE_DIM, NORMALIZERS
from seedvii.train import GpuData, fold_norm_stats


class _DS:
    """Two subjects x two sessions x two clips of 20 windows; the first 13
    windows of every clip are far off scale, the last 7 are not."""

    def __init__(self):
        rng = np.random.default_rng(0)
        n = 20
        X_eeg, X_eye, subject, session, clip = [], [], [], [], []
        for s in (1, 2):
            for k in (0, 1):
                for c in (1, 2):
                    shift = np.where(np.arange(n) < n - 7, 1000.0, 10.0 * (s + k))
                    X_eeg.append(rng.normal(0, 1, (n, EEG_DIM)) + shift[:, None])
                    X_eye.append(rng.normal(0, 1, (n, EYE_DIM)) + shift[:, None])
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


FOLD = SimpleNamespace(train_clips=[1, 2])


def test_registered_as_a_normalizer():
    assert "per_session_selected" in NORMALIZERS


def test_selected_windows_are_centred_per_session():
    gpu = GpuData(_DS(), device="cpu")
    idx = torch.arange(len(gpu.y))
    stats = fold_norm_stats(gpu, "per_session_selected", idx, FOLD, "last7:last7")
    out, _ = gpu.normalised(idx, "per_session_selected", stats)
    last = gpu.win_pos >= gpu.win_n - 7
    for s in (1, 2):
        for k in (0, 1):
            m = (gpu.subject == s) & (gpu.session == k) & last
            assert abs(float(out[m].mean())) < 1e-3


def test_unselected_windows_reach_no_statistic():
    ds = _DS()
    gpu = GpuData(ds, device="cpu")
    ds2 = _DS()
    first = np.concatenate([np.arange(20) < 13] * 8)
    ds2.X_eeg[first] *= -7.0
    gpu2 = GpuData(ds2, device="cpu")
    idx = torch.arange(len(gpu.y))
    o1, _ = gpu.normalised(idx, "per_session_selected",
                           fold_norm_stats(gpu, "per_session_selected", idx, FOLD, "last7:last7"))
    o2, _ = gpu2.normalised(idx, "per_session_selected",
                            fold_norm_stats(gpu2, "per_session_selected", idx, FOLD, "last7:last7"))
    keep = torch.from_numpy(~first)
    assert torch.equal(o1[keep], o2[keep])


def test_needs_one_rule_that_selects():
    gpu = GpuData(_DS(), device="cpu")
    idx = torch.arange(len(gpu.y))
    with pytest.raises(ValueError, match="one window rule"):
        fold_norm_stats(gpu, "per_session_selected", idx, FOLD, "all:all")
    with pytest.raises(ValueError, match="one window rule"):
        fold_norm_stats(gpu, "per_session_selected", idx, FOLD, "all:last7")
