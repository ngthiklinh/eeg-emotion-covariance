import os

import numpy as np
import pytest
import scipy.io

from seedvii.config import EYE_DIM
from seedvii.data import _cache_path, load_all, load_subject
from seedvii.datasets import FACED, SEEDVII


def _write_faced_like(root, sid, n_win=7, width=150, drop=()):
    os.makedirs(os.path.join(root, "EEG_Features"), exist_ok=True)
    rng = np.random.default_rng(sid)
    mats = {f"de800lds_{c}": rng.standard_normal((n_win, 5, width // 5))
            for c in FACED.all_clips if c not in drop}
    scipy.io.savemat(os.path.join(root, "EEG_Features", f"{sid}.mat"), mats)


def test_faced_loads_without_eye(tmp_path):
    for s in (1, 2):
        _write_faced_like(tmp_path, s)
    ds = load_all(str(tmp_path), feature="de800lds", spec=FACED)
    assert ds.spec is FACED
    assert ds.subject_ids == [1, 2]
    assert ds.X_eeg.shape == (2 * 28 * 7, 150)
    assert ds.X_eye.shape == (2 * 28 * 7, EYE_DIM) and not ds.X_eye.any()
    assert set(ds.session.tolist()) == {0}
    assert sorted(np.unique(ds.y).tolist()) == list(range(9))
    assert (ds.y[ds.clip_id == 13] == 4).all()


def test_missing_clip_is_refused(tmp_path):
    _write_faced_like(tmp_path, 1, drop=(28,))
    with pytest.raises(ValueError, match="clips missing"):
        load_all(str(tmp_path), feature="de800lds", spec=FACED)


def test_cache_names_do_not_collide_across_datasets(tmp_path):
    root, cache = tmp_path / "f", tmp_path / "cache"
    _write_faced_like(str(root), 1)
    load_subject(1, str(root), str(cache), "de800lds", spec=FACED)
    assert sorted(os.listdir(cache)) == ["faced_subject_01_de800lds.npz"]
    again = load_subject(1, str(root), str(cache), "de800lds", spec=FACED)
    assert again.X_eeg.shape == (28 * 7, 150)


def test_seedvii_cache_name_unchanged():
    assert _cache_path("/c", 3, "de_LDS") == "/c/subject_03_de_LDS.npz"
    assert _cache_path("/c", 3, "de_LDS", SEEDVII) == "/c/subject_03_de_LDS.npz"


def test_seedvii_dataset_default_spec(synthetic_ds):
    assert synthetic_ds.spec is SEEDVII
