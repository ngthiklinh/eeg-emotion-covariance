"""Anti-leakage tests.  These are the reason the harness exists."""

import numpy as np
import pytest

from seedvii.config import ALL_CLIPS, CLIPS_BY_EMOTION, N_CLASSES, N_LOCO_ROUNDS
from seedvii.splits import build_folds, loco_rounds, neutral_exposure


# --------------------------------------------------------------------------- #
#  Round construction
# --------------------------------------------------------------------------- #

def test_every_round_holds_out_one_clip_per_emotion():
    from seedvii.config import CLIP_LABEL
    for seed in (0, 1, 2):
        for held in loco_rounds(seed):
            assert len(held) == N_CLASSES
            assert sorted(CLIP_LABEL[c] for c in held) == list(range(N_CLASSES))


def test_each_basic_emotion_clip_tested_exactly_once_per_seed():
    from seedvii.config import CLIP_LABEL
    for seed in (0, 1, 2):
        seen = [c for held in loco_rounds(seed) for c in held]
        for cls in range(1, N_CLASSES):          # skip neutral, it cycles
            clips = [c for c in seen if CLIP_LABEL[c] == cls]
            assert sorted(clips) == CLIPS_BY_EMOTION[cls], f"seed {seed} class {cls}"


def test_neutral_cycles_with_four_repeats():
    """8 clips stretched over 12 rounds -> exactly four are tested twice."""
    for seed in (0, 1, 2, 3):
        counts = neutral_exposure(seed)
        assert sum(counts.values()) == N_LOCO_ROUNDS
        assert sorted(counts.values()) == [1, 1, 1, 1, 2, 2, 2, 2]


def test_neutral_repeat_set_varies_across_seeds():
    """Otherwise the same four clips would be over-weighted in every run."""
    repeats = {frozenset(c for c, n in neutral_exposure(s).items() if n == 2)
               for s in range(6)}
    assert len(repeats) > 1, "neutral cycling is not seed-dependent"


def test_loco_rounds_honours_a_reduced_round_count():
    """4 rounds instead of 12 is addendum D4 option (c): 3x cheaper on the
    stimulus axis, used to size the gap before committing the full sweep."""
    rounds = loco_rounds(seed=0, n_rounds=4)
    assert len(rounds) == 4
    for held in rounds:
        assert len(held) == N_CLASSES
        assert len(set(held)) == N_CLASSES


def test_reduced_rounds_are_a_prefix_of_the_full_schedule():
    """So a 4-round screen and a later 12-round run agree on rounds 0-3 and the
    cheap result is not thrown away when the full sweep runs."""
    assert loco_rounds(seed=0, n_rounds=4) == loco_rounds(seed=0)[:4]


@pytest.mark.parametrize("cell", ["S2", "S3p", "S4"])
def test_build_folds_scales_with_round_count(synthetic_ds, cell):
    assert len(build_folds(synthetic_ds, cell, seed=0, n_rounds=4)) == 4 * 20


def test_rounds_are_seed_dependent():
    assert loco_rounds(0) != loco_rounds(1)


# --------------------------------------------------------------------------- #
#  Cell invariants
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cell", ["S1", "S2", "S3", "S3p", "S4"])
def test_all_folds_pass_their_own_checks(synthetic_ds, cell):
    folds = build_folds(synthetic_ds, cell, seed=0)
    assert folds
    for f in folds:
        f.check(synthetic_ds)


@pytest.mark.parametrize("cell,expected", [("S3", 20), ("S3p", 240), ("S4", 240),
                                           ("S2", 240), ("S1", 80)])
def test_fold_counts(synthetic_ds, cell, expected):
    assert len(build_folds(synthetic_ds, cell, seed=0)) == expected


@pytest.mark.parametrize("cell", ["S3", "S3p", "S4"])
def test_test_subject_never_appears_in_training(synthetic_ds, cell):
    ds = synthetic_ds
    for f in build_folds(ds, cell, seed=0):
        train_subs = set(ds.subject[f.train_idx].tolist())
        val_subs = set(ds.subject[f.val_idx].tolist())
        assert f.test_subject not in train_subs
        assert f.test_subject not in val_subs
        assert not (train_subs & val_subs), "inner-val subjects must be disjoint from train"


@pytest.mark.parametrize("cell", ["S2", "S4"])
def test_stimulus_held_out_cells_have_no_clip_overlap(synthetic_ds, cell):
    ds = synthetic_ds
    for f in build_folds(ds, cell, seed=0):
        train_clips = set(ds.clip_id[f.train_idx].tolist())
        val_clips = set(ds.clip_id[f.val_idx].tolist())
        test_clips = set(ds.clip_id[f.test_idx].tolist())
        assert not (train_clips & test_clips), f.key
        assert not (val_clips & test_clips), f.key


def test_s3p_control_is_stimulus_seen(synthetic_ds):
    """S3p is the control: its test clips must be inside the training clip set,
    otherwise it is just another S4 and the endpoint means nothing."""
    ds = synthetic_ds
    for f in build_folds(ds, "S3p", seed=0):
        train_clips = set(ds.clip_id[f.train_idx].tolist())
        test_clips = set(ds.clip_id[f.test_idx].tolist())
        assert test_clips <= train_clips, f"{f.key}: S3p test clip was not in training"


def test_s3p_and_s4_share_the_same_training_clip_set(synthetic_ds):
    """The whole point of the control: train size and content matched, so the
    only difference is whether the test clips were seen."""
    ds = synthetic_ds
    a = {f.round_idx: tuple(f.train_clips) for f in build_folds(ds, "S3p", seed=0)}
    b = {f.round_idx: tuple(f.train_clips) for f in build_folds(ds, "S4", seed=0)}
    assert a.keys() == b.keys()
    for r in a:
        assert a[r] == b[r], f"round {r}: train clip sets diverge"
        assert len(a[r]) == 80 - N_CLASSES == 73


def test_s3p_and_s4_test_sets_are_the_same_size_in_clips(synthetic_ds):
    """Matching test size too, so the paired comparison is not also a
    comparison of test-set variance."""
    ds = synthetic_ds
    for cell in ("S3p", "S4"):
        for f in build_folds(ds, cell, seed=0):
            assert len(f.test_clips) == N_CLASSES


def test_every_test_set_carries_all_seven_classes(synthetic_ds):
    ds = synthetic_ds
    for cell in ("S1", "S2", "S3", "S3p", "S4"):
        for f in build_folds(ds, cell, seed=0):
            assert len(np.unique(ds.y[f.test_idx])) == N_CLASSES, f.key


def test_within_subject_cells_use_one_subject_only(synthetic_ds):
    ds = synthetic_ds
    for cell in ("S1", "S2"):
        for f in build_folds(ds, cell, seed=0):
            for part in (f.train_idx, f.val_idx, f.test_idx):
                assert set(ds.subject[part].tolist()) == {f.test_subject}


def test_s1_is_stimulus_seen(synthetic_ds):
    """S1 is the leakage upper bound: train and test share clips by design."""
    ds = synthetic_ds
    f = build_folds(ds, "S1", seed=0)[0]
    train_clips = set(ds.clip_id[f.train_idx].tolist())
    test_clips = set(ds.clip_id[f.test_idx].tolist())
    assert len(train_clips & test_clips) > 70


def test_fold_keys_are_unique(synthetic_ds):
    for cell in ("S1", "S2", "S3", "S3p", "S4"):
        keys = [f.key for f in build_folds(synthetic_ds, cell, seed=0)]
        assert len(keys) == len(set(keys))


def test_folds_are_deterministic_for_a_seed(synthetic_ds):
    a = build_folds(synthetic_ds, "S4", seed=1)
    b = build_folds(synthetic_ds, "S4", seed=1)
    for x, y in zip(a, b):
        assert x.key == y.key
        assert np.array_equal(x.test_idx, y.test_idx)


def test_fold_sizes_are_reported_and_unequal(synthetic_ds):
    """D2: clip durations vary, so LOCO rounds are not equal-sized. The harness
    must expose that rather than hide it."""
    sizes = [f.sizes()["test"] for f in build_folds(synthetic_ds, "S4", seed=0)]
    assert len(set(sizes)) > 1
