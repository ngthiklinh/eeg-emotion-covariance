"""S2p -- the paper's own subject-dependent protocol (Table III, 58.11 %).

Our S2 does NOT reproduce it: S2's KNN scores 26.56 % against the paper's
36.43 %, so the two protocols differ before any model is involved.  S2p exists
to close that gap, and the acceptance test is the KNN anchor -- exactly the
check that validated S3 (20.63 vs 20.85).

Section V-B: "merge all four sessions per subject, split into the four folds of
Fig. 1, 4-fold CV, average.  A separate model per subject."
"""
import numpy as np
import pytest

from seedvii.config import ALL_CLIPS, CELLS, CLIP_LABEL, CLIP_SESSION, N_CLASSES
from seedvii.splits import build_folds, paper_sd_folds


def test_registered():
    assert "S2p" in CELLS


def test_four_folds_of_twenty_clips_partitioning_all_eighty():
    folds = paper_sd_folds()
    assert len(folds) == 4
    assert all(len(f) == 20 for f in folds)
    union = sorted(c for f in folds for c in f)
    assert union == ALL_CLIPS, "the four folds must partition all 80 clips exactly"


def test_each_fold_is_one_block_from_every_session():
    """Fold k = clips at positions 5k..5k+5 of each of the four sessions."""
    for k, fold in enumerate(paper_sd_folds()):
        by_session = {}
        for c in fold:
            by_session.setdefault(CLIP_SESSION[c], []).append(c)
        assert sorted(by_session) == [0, 1, 2, 3], f"fold {k} misses a session"
        assert all(len(v) == 5 for v in by_session.values()), \
            f"fold {k} does not take exactly 5 clips per session"


def test_every_fold_carries_all_seven_emotions():
    """Each session presents only 5 of the 7 emotions, so this only works
    because the fold pools one block from all four sessions."""
    for k, fold in enumerate(paper_sd_folds()):
        assert len({CLIP_LABEL[c] for c in fold}) == N_CLASSES, f"fold {k}"


def test_deterministic_no_seed():
    assert paper_sd_folds() == paper_sd_folds()


def test_train_sixty_test_twenty(synthetic_ds):
    """The paper trains on 3 folds and tests on 1. Our S2 trains on 66 and tests
    on 7 -- that difference is what this cell exists to remove."""
    folds = build_folds(synthetic_ds, "S2p", seed=0)
    assert len(folds) == 4 * len(synthetic_ds.subject_ids)
    for f in folds:
        assert len(f.train_clips) == 60
        assert len(f.test_clips) == 20


def test_no_validation_split(synthetic_ds):
    """The paper describes none, so the cell must not invent one."""
    for f in build_folds(synthetic_ds, "S2p", seed=0):
        assert len(f.val_idx) == 0
        assert f.val_subjects == []


def test_within_subject_and_clip_disjoint(synthetic_ds):
    for f in build_folds(synthetic_ds, "S2p", seed=0):
        f.check(synthetic_ds)
        assert set(synthetic_ds.subject[f.train_idx].tolist()) == {f.test_subject}
        assert set(synthetic_ds.subject[f.test_idx].tolist()) == {f.test_subject}
        trc = set(synthetic_ds.clip_id[f.train_idx].tolist())
        tec = set(synthetic_ds.clip_id[f.test_idx].tolist())
        assert not (trc & tec)


def test_uses_the_within_subject_batch_size():
    """Section V-A: 64 for subject-dependent, 256 for cross-subject."""
    from seedvii.config import BATCH_SIZE_CROSS, BATCH_SIZE_WITHIN
    from seedvii.train import TrainConfig
    assert TrainConfig().batch_size("S2p") == BATCH_SIZE_WITHIN
    assert TrainConfig().batch_size("S3") == BATCH_SIZE_CROSS


def test_runner_refuses_checkpoint_selection_without_a_validation_split(
        synthetic_ds, monkeypatch, tmp_path):
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    with pytest.raises(SystemExit, match="select-metric final"):
        R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                "--cells", "S2p", "--methods", "knn", "--dry-run"])
    rc = R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o2"),
                 "--cells", "S2p", "--methods", "knn",
                 "--select-metric", "final", "--dry-run"])
    assert rc == 0


def test_runs_end_to_end(synthetic_ds):
    from seedvii.train import GpuData, TrainConfig, run_fold
    gpu = GpuData(synthetic_ds, device="cpu")
    fold = build_folds(synthetic_ds, "S2p", seed=0)[0]
    fold.check(synthetic_ds)
    row = run_fold(gpu, fold, "maet", {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4},
                   seed=0, cfg=TrainConfig(max_epochs=2, schedule_epochs=2, patience=2,
                                           warmup_epochs=1, device="cpu", modality="eeg",
                                           select_metric="final", normalizer="per_session"))
    assert row["cell"] == "S2p" and np.isfinite(row["accuracy"])
