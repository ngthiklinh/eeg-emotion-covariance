"""S5 -- pooled, clip-disjoint, no subject held out.

S5 exists to test one hypothesis: that the paper's 40.90 % "cross-subject"
number was measured with the split taken over *stimulus* only, leaving the test
subject's own other clips in the training set.

The thing that must not happen is S5 quietly behaving like S4 (which holds the
subject out) or like S2 (which trains on the test subject alone).  Either would
answer a different question while looking like it answered this one, so the
defining property is asserted directly rather than inferred from an accuracy.
"""
import numpy as np
import pytest

from seedvii.config import ALL_CLIPS, CELLS, N_CLASSES
from seedvii.splits import build_folds


@pytest.fixture(scope="module")
def folds(synthetic_ds):
    return build_folds(synthetic_ds, "S5", seed=0, n_rounds=3)


def test_s5_is_registered_as_a_cell():
    assert "S5" in CELLS


def test_every_fold_passes_its_own_invariants(synthetic_ds, folds):
    for f in folds:
        f.check(synthetic_ds)


def test_the_test_subject_is_in_training(synthetic_ds, folds):
    """The defining property. If this fails, S5 has become S4."""
    for f in folds:
        trs = set(synthetic_ds.subject[f.train_idx].tolist())
        assert f.test_subject in trs, f.key


def test_all_twenty_subjects_are_pooled_into_training(synthetic_ds, folds):
    """If this fails, S5 has become S2 (one subject alone)."""
    for f in folds:
        trs = set(synthetic_ds.subject[f.train_idx].tolist())
        assert trs == set(synthetic_ds.subject_ids), f.key


def test_the_split_is_by_clip_not_by_subject(synthetic_ds, folds):
    for f in folds:
        trc = set(synthetic_ds.clip_id[f.train_idx].tolist())
        vac = set(synthetic_ds.clip_id[f.val_idx].tolist())
        tec = set(synthetic_ds.clip_id[f.test_idx].tolist())
        assert not (trc & tec), f"{f.key}: train/test clip overlap"
        assert not (vac & tec), f"{f.key}: val/test clip overlap"
        assert not (trc & vac), f"{f.key}: train/val clip overlap"


def test_test_set_is_one_subject_only(synthetic_ds, folds):
    """Accuracy has to stay per-subject, or the sd is not comparable to the
    paper's 5.52."""
    for f in folds:
        assert set(synthetic_ds.subject[f.test_idx].tolist()) == {f.test_subject}


def test_every_test_set_carries_all_seven_classes(synthetic_ds, folds):
    for f in folds:
        assert len(np.unique(synthetic_ds.y[f.test_idx])) == N_CLASSES


def test_one_fold_per_subject_per_round(synthetic_ds, folds):
    n_subj = len(synthetic_ds.subject_ids)
    assert len(folds) == 3 * n_subj
    for r in range(3):
        in_round = [f for f in folds if f.round_idx == r]
        assert sorted(f.test_subject for f in in_round) == sorted(synthetic_ds.subject_ids)


def test_folds_in_a_round_share_one_training_set(synthetic_ds, folds):
    """Documented redundancy: within a round only test_idx varies. If this ever
    stops holding, the per-round cost model in config.py is wrong."""
    for r in range(3):
        in_round = [f for f in folds if f.round_idx == r]
        first = in_round[0]
        for f in in_round[1:]:
            assert np.array_equal(f.train_idx, first.train_idx)
            assert np.array_equal(f.val_idx, first.val_idx)


def test_s5_differs_from_s2_only_in_who_is_in_training(synthetic_ds):
    """The comparison is the whole point, so the clip partition must be
    identical -- same rounds, same validation draw. Otherwise a difference in
    accuracy could come from a different split rather than from pooling."""
    s2 = build_folds(synthetic_ds, "S2", seed=0, n_rounds=3)
    s5 = build_folds(synthetic_ds, "S5", seed=0, n_rounds=3)
    assert len(s2) == len(s5)

    key = lambda f: (f.round_idx, f.test_subject)          # noqa: E731
    for a, b in zip(sorted(s2, key=key), sorted(s5, key=key)):
        assert a.train_clips == b.train_clips, "clip partition diverged from S2"
        assert a.test_clips == b.test_clips
        # Same test set, different training set: that is the contrast.
        assert np.array_equal(a.test_idx, b.test_idx)
        assert len(b.train_idx) > len(a.train_idx), \
            "S5 must train on more data than S2 -- it pools 20 subjects"


def test_rounds_are_a_prefix(synthetic_ds):
    """Matches the S2/S3p/S4 contract: a cheap run resumes into a full one."""
    short = build_folds(synthetic_ds, "S5", seed=0, n_rounds=2)
    long = build_folds(synthetic_ds, "S5", seed=0, n_rounds=5)
    key = lambda f: (f.round_idx, f.test_subject)          # noqa: E731
    for a, b in zip(sorted(short, key=key), sorted(long, key=key)[:len(short)]):
        assert a.key == b.key
        assert np.array_equal(a.test_idx, b.test_idx)


def test_s5_check_rejects_a_fold_that_held_the_subject_out(synthetic_ds):
    """Directly exercise the guard: mislabel an S4-shaped fold as S5."""
    f = build_folds(synthetic_ds, "S4", seed=0, n_rounds=1)[0]
    f.cell = "S5"
    with pytest.raises(AssertionError, match="this is S4"):
        f.check(synthetic_ds)


def test_s5_runs_end_to_end(synthetic_ds):
    """maet_at must engage its adversary here -- the hypothesis is that the
    paper ran exactly this method under exactly this split."""
    from seedvii.train import GpuData, TrainConfig, run_fold
    gpu = GpuData(synthetic_ds, device="cpu")
    fold = build_folds(synthetic_ds, "S5", seed=0, n_rounds=1)[0]
    fold.check(synthetic_ds)
    row = run_fold(gpu, fold, "maet_at",
                   {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=TrainConfig(max_epochs=2, patience=2, warmup_epochs=1,
                                           device="cpu", modality="eeg",
                                           normalizer="per_session"))
    assert row["cell"] == "S5"
    assert np.isfinite(row["accuracy"])
    assert row["n_train_subjects"] == len(synthetic_ds.subject_ids)
