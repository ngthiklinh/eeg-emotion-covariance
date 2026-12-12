"""Per-window emotional-evocation intensity, from the dataset's own index.

The paper's abstract says: "The filtering of data for high emotional evocation
using continuous labels proved to be effective in the experiments."  Every
number in this project was computed on ALL 69,742 windows, because
``EEG_Features/*.mat`` carries no intensity -- it exists only in
``prepared_release/sample_index.csv``, which nothing here read until now.

Two facts shape the API:

  * intensity varies WITHIN a clip (median sd 0.205 across a clip's windows),
    so it is a genuine per-window label. Filtering removes the stretches where
    the emotion has not yet risen, not whole clips -- which is why it does not
    disturb the stimulus-held-out cells.
  * neutral windows carry NaN, exactly 6,640 of them, matching the neutral
    count. A neutral clip has no target emotion whose evocation could be
    scored. NaN fails every comparison, so ANY ``>= threshold`` filter drops
    the neutral class entirely and the task becomes 6-way, chance 16.67%.
    Callers are expected to say so rather than quietly compare against 14.29%.

Alignment is the hazard. The index is 0-based over subjects and clips while
this harness is 1-based, and a one-row shift would attach every window to its
neighbour's intensity with nothing raising an error. ``load_intensity``
therefore verifies the per-(subject, clip) window counts against the dataset
itself and refuses to return anything if they disagree.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, Tuple

import numpy as np

Key = Tuple[int, int]          # (subject, clip), both 1-based


def read_index(path: str) -> Dict[Key, np.ndarray]:
    """{(subject, clip): intensity per window, in window order}."""
    rows: Dict[Key, list] = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        need = {"subject_id", "clip_id", "win_idx", "intensity"}
        missing = need - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for r in reader:
            key = (int(r["subject_id"]) + 1, int(r["clip_id"]) + 1)
            rows.setdefault(key, []).append(
                (int(r["win_idx"]), float(r["intensity"])))
    out = {}
    for key, pairs in rows.items():
        pairs.sort()
        idx = [i for i, _ in pairs]
        if idx != list(range(len(idx))):
            raise ValueError(
                f"{path}: subject {key[0]} clip {key[1]} has win_idx {idx[:5]}..., "
                "not 0..n-1. The rows are not one contiguous window sequence, so "
                "position in this file cannot be trusted to mean window order.")
        out[key] = np.array([v for _, v in pairs], dtype=np.float64)
    return out


def align(index: Dict[Key, np.ndarray], counts: Dict[Key, int]) -> None:
    """Raise unless the index describes exactly the windows the dataset has.

    ``counts`` is {(subject, clip): n_windows} taken from the features actually
    loaded. Any mismatch means the two orderings disagree, and a silent
    mismatch would give every window its neighbour's intensity.
    """
    missing = sorted(set(counts) - set(index))
    extra = sorted(set(index) - set(counts))
    if missing or extra:
        raise ValueError(
            f"intensity index does not cover the same (subject, clip) set: "
            f"{len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} extra (e.g. {extra[:3]})")
    bad = [(k, len(index[k]), counts[k]) for k in counts if len(index[k]) != counts[k]]
    if bad:
        raise ValueError(
            f"{len(bad)} (subject, clip) pairs have a different window count in "
            f"the index than in the features, e.g. {bad[:3]} as "
            f"(key, index_n, feature_n). Alignment is not safe.")


def intensity_vector(index: Dict[Key, np.ndarray], subject: np.ndarray,
                     clip: np.ndarray) -> np.ndarray:
    """Intensity for each sample, given the harness's per-sample subject/clip.

    Samples of one (subject, clip) are assumed contiguous and in window order,
    which is how :mod:`seedvii.data` builds them; ``align`` has already checked
    the counts agree.
    """
    out = np.full(len(subject), np.nan, dtype=np.float64)
    start = 0
    while start < len(subject):
        s, c = int(subject[start]), int(clip[start])
        end = start
        while end < len(subject) and int(subject[end]) == s and int(clip[end]) == c:
            end += 1
        vals = index.get((s, c))
        if vals is None or len(vals) != end - start:
            raise ValueError(
                f"subject {s} clip {c}: dataset has {end - start} windows, "
                f"index has {0 if vals is None else len(vals)}")
        out[start:end] = vals
        start = end
    return out


def load_intensity(data_dir: str, subject: np.ndarray, clip: np.ndarray,
                   counts: Dict[Key, int]) -> np.ndarray:
    path = os.path.join(data_dir, "prepared_release", "sample_index.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Intensity filtering needs the prepared_release "
            "index; EEG_Features/*.mat does not carry intensity.")
    index = read_index(path)
    align(index, counts)
    return intensity_vector(index, subject, clip)


def keep_mask(intensity: np.ndarray, threshold: float) -> np.ndarray:
    """Windows at or above ``threshold``. NaN is dropped, which removes neutral."""
    return np.greater_equal(intensity, threshold, where=~np.isnan(intensity),
                            out=np.zeros(len(intensity), dtype=bool))
