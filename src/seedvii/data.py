"""Dataset loading and caching.

Difference from ``1.py``: **nothing is normalised here**.  ``1.py:load_subject``
z-scored each subject at load time, which silently fixes the normalisation
choice and makes the ``fit_train`` variant impossible to express.  Normalisation
is a per-fold decision and lives in :mod:`seedvii.train`.

Expected layout (either works, matching ``1.py``'s ``_find_mat``)::

    {data_dir}/EEG_Features/{sid}.mat    keys de_LDS_{1..80}, each (T, 5, 62)
    {data_dir}/EYE_Features/{sid}.mat    keys {1..80},         each (T, 33)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import EEG_DIM, EYE_DIM, V_VIEWS
from .datasets import SEEDVII, DatasetSpec


@dataclass
class SubjectData:
    """Flat, un-normalised feature arrays for one subject."""
    subject_id: int
    X_eeg: np.ndarray      # (N, 310) float32
    X_eye: np.ndarray      # (N,  33) float32
    y: np.ndarray          # (N,)     int64, 0..6
    clip_id: np.ndarray    # (N,)     int64, 1..80
    session: np.ndarray    # (N,)     int64, 0..3

    def __len__(self) -> int:
        return len(self.y)

    def clip_sizes(self) -> Dict[int, int]:
        u, c = np.unique(self.clip_id, return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))


def _find_eeg_mat(data_dir: str, sid: int) -> str:
    for c in (os.path.join(data_dir, "EEG_Features", f"{sid}.mat"),
              os.path.join(data_dir, f"{sid}.mat")):
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"EEG features for subject {sid} not found under {data_dir!r}")


def _find_eye_mat(data_dir: str, sid: int) -> str:
    for c in (os.path.join(data_dir, "EYE_Features", f"{sid}.mat"),
              os.path.join(data_dir, f"{sid}(1).mat")):
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"Eye features for subject {sid} not found under {data_dir!r}")


def subject_available(data_dir: str, sid: int, spec: DatasetSpec = SEEDVII) -> bool:
    try:
        _find_eeg_mat(data_dir, sid)
        if spec.has_eye:
            _find_eye_mat(data_dir, sid)
        return True
    except FileNotFoundError:
        return False


def check_eeg_width(width: int) -> None:
    """DE is 310 = 5 bands x 62 channels.  The covariance representation is
    9,765 = 5 x 1,953, and every model reads the EEG as five band views, so the
    width is free as long as it still divides into five of them."""
    assert width % V_VIEWS == 0, (
        f"an EEG feature must be {V_VIEWS} band views, got {width} dims "
        f"({width / V_VIEWS:.1f} per view); DE is {EEG_DIM}")


def load_subject_raw(sid: int, data_dir: str, feature: str = "de_LDS",
                     spec: DatasetSpec = SEEDVII) -> SubjectData:
    """Read one subject's ``.mat`` files and flatten to (N, D) arrays.

    A dataset without eye features gets zeros of the usual eye width, so every
    model keeps its input shape; the runner refuses any arm that would read them.
    """
    import scipy.io as sio

    eeg_mat = sio.loadmat(_find_eeg_mat(data_dir, sid))
    eye_mat = sio.loadmat(_find_eye_mat(data_dir, sid)) if spec.has_eye else None

    eeg_parts, eye_parts, ys, clips, sess = [], [], [], [], []
    missing: List[int] = []

    # spec.all_clips is ascending; for SEED-VII that is SESSION_RANGES in order.
    for clip in spec.all_clips:
        eeg_key, eye_key = f"{feature}_{clip}", str(clip)
        if eeg_key not in eeg_mat or (eye_mat is not None and eye_key not in eye_mat):
            missing.append(clip)
            continue
        eeg = eeg_mat[eeg_key]           # (T, 5, n_ch)
        t = eeg.shape[0]
        eye = (eye_mat[eye_key] if eye_mat is not None
               else np.zeros((t, EYE_DIM), dtype=np.float32))   # (T, 33)
        if eye.shape[0] != t:
            # Trim to the shorter of the two: EEG and eye are windowed
            # identically (4 s non-overlapping) but occasional off-by-one
            # occurs in the released features.
            t = min(t, eye.shape[0])
            eeg, eye = eeg[:t], eye[:t]
        # C-order reshape -> band-major indexing b*62 + c, matching legacy/1.py.
        eeg_parts.append(eeg.reshape(t, -1).astype(np.float32))
        eye_parts.append(np.asarray(eye, dtype=np.float32))
        ys.append(np.full(t, spec.clip_label[clip], dtype=np.int64))
        clips.append(np.full(t, clip, dtype=np.int64))
        sess.append(np.full(t, spec.session_of(clip), dtype=np.int64))

    if missing:
        raise ValueError(
            f"subject {sid}: {len(missing)} clips missing from the .mat files "
            f"({missing[:10]}{'...' if len(missing) > 10 else ''}). "
            f"The protocol assumes all {len(spec.all_clips)} clips are present; a partial subject "
            "would silently unbalance every leave-one-clip-out round."
        )

    data = SubjectData(
        subject_id=sid,
        X_eeg=np.vstack(eeg_parts),
        X_eye=np.vstack(eye_parts),
        y=np.concatenate(ys),
        clip_id=np.concatenate(clips),
        session=np.concatenate(sess),
    )
    check_eeg_width(data.X_eeg.shape[1])
    assert data.X_eye.shape[1] == EYE_DIM, f"expected {EYE_DIM} eye dims, got {data.X_eye.shape[1]}"
    assert set(np.unique(data.clip_id).tolist()) == set(spec.all_clips)
    return data


def _cache_path(cache_dir: str, sid: int, feature: str,
                spec: DatasetSpec = SEEDVII) -> str:
    # SEED-VII keeps its old name so every cache already on disk stays valid;
    # any other dataset is prefixed, or subject 1 of two datasets would collide.
    prefix = "" if spec is SEEDVII else f"{spec.name}_"
    return os.path.join(cache_dir, f"{prefix}subject_{sid:02d}_{feature}.npz")


def load_subject(sid: int, data_dir: str, cache_dir: Optional[str] = None,
                 feature: str = "de_LDS", spec: DatasetSpec = SEEDVII) -> SubjectData:
    """Load with an ``.npz`` cache.  ``scipy.io.loadmat`` on 20 subjects is slow
    enough that re-reading it in every worker process is a real cost."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = _cache_path(cache_dir, sid, feature, spec)
        if os.path.exists(path):
            z = np.load(path)
            return SubjectData(sid, z["X_eeg"], z["X_eye"], z["y"], z["clip_id"], z["session"])
        data = load_subject_raw(sid, data_dir, feature, spec)
        np.savez_compressed(path, X_eeg=data.X_eeg, X_eye=data.X_eye, y=data.y,
                            clip_id=data.clip_id, session=data.session)
        return data
    return load_subject_raw(sid, data_dir, feature, spec)


@dataclass
class Dataset:
    """All subjects concatenated, plus a ``subject`` index column."""
    X_eeg: np.ndarray
    X_eye: np.ndarray
    y: np.ndarray
    clip_id: np.ndarray
    session: np.ndarray
    subject: np.ndarray
    subject_ids: List[int]
    #: Last, with a default: conftest and older callers build Dataset positionally.
    spec: DatasetSpec = SEEDVII

    def __len__(self) -> int:
        return len(self.y)

    def mask(self, *, subjects=None, clips=None) -> np.ndarray:
        m = np.ones(len(self), dtype=bool)
        if subjects is not None:
            m &= np.isin(self.subject, np.asarray(list(subjects)))
        if clips is not None:
            m &= np.isin(self.clip_id, np.asarray(list(clips)))
        return m

    def summary(self) -> str:
        lines = [f"subjects={len(self.subject_ids)}  samples={len(self)}  "
                 f"eeg={self.X_eeg.shape}  eye={self.X_eye.shape}"]
        u, c = np.unique(self.clip_id, return_counts=True)
        per_clip = c / len(self.subject_ids)
        lines.append(f"samples/clip/subject: min={per_clip.min():.0f} "
                     f"max={per_clip.max():.0f} mean={per_clip.mean():.1f}")
        u, c = np.unique(self.y, return_counts=True)
        lines.append("class counts: " + ", ".join(f"{a}:{b}" for a, b in zip(u.tolist(), c.tolist())))
        return "\n".join(lines)


def load_all(data_dir: str, cache_dir: Optional[str] = None,
             feature: str = "de_LDS", subjects: Optional[List[int]] = None,
             spec: DatasetSpec = SEEDVII) -> Dataset:
    subjects = subjects or [s for s in range(1, spec.n_subjects + 1)
                            if subject_available(data_dir, s, spec)]
    if not subjects:
        raise FileNotFoundError(f"no subjects found under {data_dir!r}")

    parts = [load_subject(s, data_dir, cache_dir, feature, spec) for s in subjects]
    return Dataset(
        X_eeg=np.vstack([p.X_eeg for p in parts]),
        X_eye=np.vstack([p.X_eye for p in parts]),
        y=np.concatenate([p.y for p in parts]),
        clip_id=np.concatenate([p.clip_id for p in parts]),
        session=np.concatenate([p.session for p in parts]),
        subject=np.concatenate([np.full(len(p), p.subject_id, dtype=np.int64) for p in parts]),
        subject_ids=list(subjects),
        spec=spec,
    )
