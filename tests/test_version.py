"""The build stamp that makes a stale harness visible.

A reader that prints numbers without saying which code produced them is how
this project twice read a run against the wrong version.
"""
import os

from seedvii.version import harness_version


def test_version_is_a_non_empty_string():
    v = harness_version()
    assert isinstance(v, str) and v


def test_version_is_read_from_the_version_file(tmp_path, monkeypatch):
    import seedvii.version as mod
    stamp = tmp_path / "VERSION"
    stamp.write_text("v99-abcdef1\n")
    monkeypatch.setattr(mod, "_CANDIDATES", (str(stamp),))
    assert mod.harness_version() == "v99-abcdef1"


def test_missing_version_file_is_unknown_not_an_error(tmp_path, monkeypatch):
    """An unbuilt checkout must still run; it just cannot claim a version."""
    import seedvii.version as mod
    monkeypatch.setattr(mod, "_CANDIDATES", (str(tmp_path / "absent"),))
    assert mod.harness_version() == "unknown"


def test_blank_version_file_is_unknown(tmp_path, monkeypatch):
    import seedvii.version as mod
    stamp = tmp_path / "VERSION"
    stamp.write_text("   \n")
    monkeypatch.setattr(mod, "_CANDIDATES", (str(stamp),))
    assert mod.harness_version() == "unknown"


def test_the_repo_itself_carries_a_version(tmp_path):
    """Guards the packaging step: if make_release stops writing VERSION, the
    stamp silently degrades to 'unknown' and the guard is worthless."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.exists(os.path.join(root, "VERSION")), \
        "repo has no VERSION file -- scripts/make_release.sh writes it"


def test_result_rows_carry_the_harness_version(synthetic_ds):
    """Provenance must travel with the numbers. A results/ directory read six
    months later is worthless if it cannot say which code wrote it."""
    from seedvii.splits import build_folds
    from seedvii.train import GpuData, TrainConfig, run_fold

    gpu = GpuData(synthetic_ds, device="cpu")
    fold = build_folds(synthetic_ds, "S3", seed=0, n_val_subjects=2)[0]
    cfg = TrainConfig(max_epochs=1, patience=1, warmup_epochs=0, device="cpu")
    row = run_fold(gpu, fold, "maet", {"embed_dim": 32, "lr": 3e-4,
                                       "weight_decay": 1e-4}, 0, cfg)
    assert row["harness"] == harness_version()
    assert row["harness"] != "unknown", \
        "the repo VERSION file should make this concrete, not 'unknown'"
