"""Folds off SEED-VII, and proof that SEED-VII's folds did not move.

The golden file was written from the code BEFORE the dataset spec existed, so
every SEED-VII round, fold key, index set and test clip list must match it.
"""
import json
import os

import numpy as np
import pytest

from seedvii.config import EEG_DIM, EYE_DIM
from seedvii.data import Dataset
from seedvii.datasets import EMOEEGMC, FACED
from seedvii.splits import build_folds, loco_rounds

GOLD = json.load(open(os.path.join(os.path.dirname(__file__), "data",
                                   "loco_rounds_seedvii.json")))


def test_seedvii_rounds_unchanged():
    for s, rounds in GOLD["rounds"].items():
        assert loco_rounds(int(s)) == rounds


def test_seedvii_folds_unchanged(synthetic_ds):
    for key, want in GOLD["folds"].items():
        cell, seed = key.split("|")
        got = [[f.key, int(f.train_idx.sum()), int(f.val_idx.sum()), int(f.test_idx.sum()),
                [int(x) for x in f.test_clips]]
               for f in build_folds(synthetic_ds, cell, int(seed))]
        assert got == want, key


def _ds(spec, n_sub=8, n_win=7):
    Xe, Xy, y, clip, sess, subj = [], [], [], [], [], []
    rng = np.random.default_rng(0)
    subs = list(range(1, n_sub + 1))
    for s in subs:
        for c in spec.all_clips:
            Xe.append(rng.standard_normal((n_win, EEG_DIM), dtype=np.float32))
            Xy.append(np.zeros((n_win, EYE_DIM), np.float32))
            y.append(np.full(n_win, spec.clip_label[c], np.int64))
            clip.append(np.full(n_win, c, np.int64))
            sess.append(np.zeros(n_win, np.int64))
            subj.append(np.full(n_win, s, np.int64))
    return Dataset(np.vstack(Xe), np.vstack(Xy), np.concatenate(y), np.concatenate(clip),
                   np.concatenate(sess), np.concatenate(subj), subs, spec)


@pytest.fixture(scope="module")
def faced_ds():
    return _ds(FACED)


def test_faced_rounds_hold_one_clip_per_class():
    rounds = loco_rounds(0, spec=FACED)
    assert len(rounds) == 3
    for held in rounds:
        assert len(held) == 9 and len(set(held)) == 9
        assert sorted(FACED.clip_label[c] for c in held) == list(range(9))
    non_neutral = [c for r in rounds for c in r if FACED.clip_label[c] != 4]
    assert len(set(non_neutral)) == 24            # every non-neutral clip tested once


def test_rounds_are_a_prefix_off_seedvii():
    assert loco_rounds(1, 2, spec=FACED) == loco_rounds(1, spec=FACED)[:2]
    with pytest.raises(ValueError):
        loco_rounds(0, 4, spec=FACED)


@pytest.mark.parametrize("cell", ["S3", "S3p", "S4"])
def test_faced_cells_build_and_check(faced_ds, cell):
    folds = build_folds(faced_ds, cell, 0)
    assert len(folds) == (8 if cell == "S3" else 8 * 3)
    for f in folds:
        f.check(faced_ds)
        if cell == "S3":
            assert f.train_clips == FACED.all_clips
        else:
            assert len(f.train_clips) == 19 and len(f.test_clips) == 9


def test_s3p_and_s4_share_train_set(faced_ds):
    a = {(f.test_subject, f.round_idx): f for f in build_folds(faced_ds, "S3p", 0)}
    b = {(f.test_subject, f.round_idx): f for f in build_folds(faced_ds, "S4", 0)}
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k].train_idx, b[k].train_idx)
        assert np.array_equal(a[k].val_idx, b[k].val_idx)
        assert not set(b[k].test_clips) & set(b[k].train_clips)
        assert set(a[k].test_clips) <= set(a[k].train_clips)
        assert len(a[k].test_clips) == len(b[k].test_clips) == 9


def test_emoeegmc_cells_build_and_check():
    ds = _ds(EMOEEGMC, n_sub=6)
    for cell in ("S3", "S3p", "S4"):
        for f in build_folds(ds, cell, 2):
            f.check(ds)


@pytest.mark.parametrize("cell", ["S1", "S2", "S5", "S2p"])
def test_other_cells_refused_off_seedvii(faced_ds, cell):
    with pytest.raises(ValueError, match="only S3, S3p and S4"):
        build_folds(faced_ds, cell, 0)
