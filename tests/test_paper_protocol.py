"""The paper's own LOSO protocol, section V-C, verbatim:

    "For each subject, a model is trained with the data from the other 19
     subjects used as the training set and the particular data from the target
     subject used as the test set."

No validation set is mentioned, and the official model.py defaults to
``num_domains=19``.  With nothing held out there is nothing to early-stop on and
no checkpoint to select, so the reported model is whatever the final epoch
produces -- which is also the only way lambda and gamma can be functions of a
known total step count T (section IV-A-5).

Our harness has been doing something else: 16 training subjects, and the
checkpoint that scored best on the 3 held-out ones, which lands at ``best_epoch``
median 7 of 50.  Two differences at once, neither examined until now.

The epoch budget is pre-registered rather than selected, because §V-A publishes
only ranges and describes no selection procedure.  A fixed budget with the grid
averaged is the honest reading; picking the budget on test is what this whole
harness exists to avoid.
"""

import numpy as np
import pytest

from seedvii.config import ALL_CLIPS, CLIP_LABEL, CLIP_SESSION, EEG_DIM, EYE_DIM
from seedvii.data import Dataset
from seedvii.splits import build_folds
from seedvii.train import GpuData, TrainConfig, run_fold

HP = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}


@pytest.fixture(scope="module")
def tiny_ds() -> Dataset:
    rng = np.random.default_rng(5)
    subjects = list(range(1, 7))
    t = 3
    Xe, Xy, y, clip, sess, subj = [], [], [], [], [], []
    for s in subjects:
        for c in ALL_CLIPS:
            Xe.append(rng.standard_normal((t, EEG_DIM), dtype=np.float32))
            Xy.append(rng.standard_normal((t, EYE_DIM), dtype=np.float32))
            y.append(np.full(t, CLIP_LABEL[c], dtype=np.int64))
            clip.append(np.full(t, c, dtype=np.int64))
            sess.append(np.full(t, CLIP_SESSION[c], dtype=np.int64))
            subj.append(np.full(t, s, dtype=np.int64))
    return Dataset(np.vstack(Xe), np.vstack(Xy), np.concatenate(y), np.concatenate(clip),
                   np.concatenate(sess), np.concatenate(subj), subjects)


@pytest.fixture(scope="module")
def gpu(tiny_ds):
    return GpuData(tiny_ds, device="cpu")


def _cfg(**kw):
    base = dict(max_epochs=3, patience=3, warmup_epochs=1, device="cpu", modality="eeg")
    base.update(kw)
    return TrainConfig(**base)


# --------------------------------------------------------------------------- #
#  All 19 subjects train; nothing is held back
# --------------------------------------------------------------------------- #

def test_zero_val_subjects_trains_on_every_other_subject(tiny_ds):
    n = len(tiny_ds.subject_ids)
    f = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    assert len(f.train_subjects) == n - 1, "only the test subject may be excluded"
    assert f.val_subjects == []
    assert len(f.val_idx) == 0


def test_zero_val_still_excludes_the_test_subject(tiny_ds):
    """The one invariant that must survive: no test subject in training."""
    f = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    f.check(tiny_ds)
    assert f.test_subject not in f.train_subjects


def test_default_still_holds_three_subjects_back(tiny_ds):
    """The existing 27.82 % baseline must remain reproducible."""
    f = build_folds(tiny_ds, "S3", seed=0)[0]
    assert len(f.val_subjects) == 3


# --------------------------------------------------------------------------- #
#  With no validation set there is nothing to select on
# --------------------------------------------------------------------------- #

def test_final_selection_reports_the_last_epoch(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0,
                   cfg=_cfg(select_metric="final"))
    assert row["epochs_run"] == 3, "a fixed budget must run every epoch"
    assert row["best_epoch"] == 3, "the reported model is the final one"
    assert row["select_metric"] == "final"
    assert 0.0 <= row["accuracy"] <= 1.0


def test_zero_val_forces_final_selection(gpu, tiny_ds):
    """Asking to select on a validation set that does not exist must not silently
    fall back to something arbitrary."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    with pytest.raises(ValueError, match="no validation"):
        run_fold(gpu, fold, "maet", HP, seed=0,
                 cfg=_cfg(select_metric="macro_f1"))


def test_final_selection_never_early_stops(gpu, tiny_ds):
    """Early stopping needs a validation signal; with none, patience is meaningless
    and the budget must be honoured exactly."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0,
                   cfg=_cfg(max_epochs=4, patience=1, select_metric="final"))
    assert row["epochs_run"] == 4


def test_test_set_still_read_exactly_once(gpu, tiny_ds):
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0,
                   cfg=_cfg(select_metric="final"))
    assert np.isfinite(row["accuracy"])       # a second read would have raised


def test_row_records_the_protocol(gpu, tiny_ds):
    """A results directory mixing protocols has to be separable afterwards."""
    fold = build_folds(tiny_ds, "S3", seed=0, n_val_subjects=0)[0]
    row = run_fold(gpu, fold, "maet", HP, seed=0,
                   cfg=_cfg(select_metric="final"))
    assert row["n_val_subjects"] == 0
    assert row["n_train_subjects"] == len(tiny_ds.subject_ids) - 1
    assert row["select_metric"] == "final"
