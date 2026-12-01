"""Guards on the runner's bookkeeping.

These cover a chain of silent failures found in review 2026-08-09.  A job could
train to completion, fail to serialise, be recorded as an error row, be counted
as *done* by the resume logic so it was never retried, and still leave the
process exit code at 0 -- while the documented pre-flight smoke run was
structurally unable to reach the affected cells.  Each link is cheap to assert
and expensive to discover from a finished run.
"""

import json

import pytest

from seedvii.runner import (Job, _completed_ids, enumerate_jobs, failure_exit_code,
                            subsample_jobs)
from seedvii.splits import loco_rounds


def test_held_out_clip_ids_are_python_ints():
    """S2 and S4 put these straight into the result row, and np.int64 is not
    JSON serialisable -- so the job would train for seconds and then throw."""
    for held in loco_rounds(seed=0):
        for c in held:
            assert type(c) is int, f"{c!r} is {type(c).__name__}, not int"


def test_error_rows_are_not_counted_as_completed(tmp_path):
    """A failed job must be retried on resume, not skipped forever."""
    (tmp_path / "worker_000.jsonl").write_text(
        json.dumps({"job_id": "good", "accuracy": 0.4}) + "\n"
        + json.dumps({"job_id": "boom", "error": "CUDA out of memory"}) + "\n")
    assert _completed_ids(str(tmp_path)) == {"good"}


def test_failure_exit_code_flags_a_mostly_failed_run():
    assert failure_exit_code(n_done=100, n_fail=0) == 0
    assert failure_exit_code(n_done=0, n_fail=50) == 1
    assert failure_exit_code(n_done=100, n_fail=100) == 1


def test_failure_exit_code_tolerates_one_transient_failure():
    """A single OOM in a long run is retried on resume; it must not abort it."""
    assert failure_exit_code(n_done=1000, n_fail=1) == 0


def test_failure_exit_code_treats_an_empty_run_as_success():
    """Every job already done is a legitimate no-op resume."""
    assert failure_exit_code(n_done=0, n_fail=0) == 0


def _spread_jobs():
    return [Job(cell, 0, fold_pos, method, 0, "fit_train", "eeg")
            for cell in ("S3", "S2", "S1", "S3p", "S4")
            for method in ("knn", "maet_at")
            for fold_pos in range(20)]


def test_subsample_keeps_every_cell_and_method():
    """``jobs[:limit]`` took a prefix, which under option_a was all S3 -- so the
    smoke run could not reach the two cells that were broken."""
    picked = subsample_jobs(_spread_jobs(), 20)
    assert len(picked) == 20
    assert {j.cell for j in picked} == {"S3", "S2", "S1", "S3p", "S4"}
    assert {j.method for j in picked} == {"knn", "maet_at"}


def test_subsample_is_a_noop_without_a_usable_limit():
    jobs = _spread_jobs()
    assert subsample_jobs(jobs, 10_000) == jobs
    assert subsample_jobs(jobs, 0) == jobs


def test_main_dry_run_wires_every_flag(synthetic_ds, monkeypatch, tmp_path, capsys):
    """main() had no coverage at all, and a kwarg attached to the wrong call there
    passed every unit test while breaking the CLI outright.  --dry-run walks the
    entire wiring path -- arg parsing, fold construction, job enumeration -- with
    no GPU and no .mat files."""
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    rc = R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                 "--cells", "S3", "--methods", "maet", "--seeds", "0",
                 "--normalizers", "per_subject", "--modality", "eye",
                 "--eye-dims", "nopupil", "--n-val-subjects", "1",
                 "--rounds", "4", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "total jobs: 360" in out, out          # 20 S3 folds x 18 configs
    assert "S3:   20 folds" in out or "S3:" in out


def test_main_dry_run_rejects_an_unknown_eye_group(synthetic_ds, monkeypatch, tmp_path):
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    with pytest.raises(SystemExit):                # argparse choices=
        R.main(["--data-dir", str(tmp_path), "--eye-dims", "pupils", "--dry-run"])


@pytest.mark.parametrize("flag,value", [
    ("--normalizers", "per_sesion"),      # the real typo class
    ("--normalizers", "per_subject,nope"),
    ("--cells", "S9"),
    ("--cells", "S3,S9"),
    ("--methods", "maet_att"),
])
def test_unknown_list_values_are_refused_at_startup(synthetic_ds, monkeypatch,
                                                    tmp_path, flag, value):
    """--normalizers/--cells/--methods are free-form comma lists that reach the
    innermost loop before anything checks them.  A `--normalizers per_session`
    run against a harness that lacked it produced 360 identical tracebacks and a
    "rows: 360/360" progress line that read like a completed sweep.  One line at
    startup is the difference between a typo costing a second and costing a night."""
    import seedvii.runner as R
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    with pytest.raises(SystemExit) as e:
        R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                flag, value, "--dry-run"])
    assert "unknown value" in str(e.value), e.value


def test_every_valid_normalizer_survives_the_startup_check(synthetic_ds, monkeypatch,
                                                           tmp_path):
    """The guard must not reject the values it is meant to allow -- including
    per_session, which is the whole point of shipping it."""
    import seedvii.runner as R
    from seedvii.config import NORMALIZERS
    monkeypatch.setattr(R, "load_all", lambda *a, **k: synthetic_ds)
    for norm in NORMALIZERS:
        rc = R.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o"),
                     "--normalizers", norm, "--cells", "S3", "--methods", "maet_at",
                     "--rounds", "2", "--dry-run"])
        assert rc == 0, norm


def test_job_id_is_unchanged_at_the_default_val_subject_count():
    """Putting n_val_subjects in the id unconditionally would orphan every row
    already on disk and silently re-run finished sweeps."""
    assert "|v" not in Job("S3", 0, 0, "maet", 0, "fit_train", "eeg").id("S3_s01_-")


def test_job_id_records_a_non_default_val_subject_count():
    """The official model.py defaults to num_domains=19, implying the authors
    trained on all 19 non-test subjects. We hold 3 back, so results at a
    different count must not collide with the default ones."""
    a = Job("S3", 0, 0, "maet", 0, "fit_train", "eeg")
    b = Job("S3", 0, 0, "maet", 0, "fit_train", "eeg", n_val_subjects=1)
    assert a.id("k") != b.id("k")
    assert b.id("k").endswith("|v1")


def test_enumerate_jobs_propagates_the_val_subject_count():
    jobs = enumerate_jobs(
        cells=["S3"], methods_per_cell={"S3": ["knn"]}, seeds=[0],
        normalizers=["fit_train"], modality="eeg", n_folds={("S3", 0): 20},
        n_val_subjects=1)
    assert jobs and all(j.n_val_subjects == 1 for j in jobs)


def test_build_folds_honours_the_val_subject_count(synthetic_ds):
    from seedvii.splits import build_folds
    for n_val, expect_train in ((3, 16), (1, 18)):
        f = build_folds(synthetic_ds, "S3", seed=0, n_val_subjects=n_val)[0]
        assert len(f.val_subjects) == n_val
        assert len(f.train_subjects) == expect_train


def test_out_dir_lock_blocks_a_second_live_runner(tmp_path):
    """Two runners on one --out share worker_NNN.jsonl names and duplicate work.
    It has happened twice by hand; a lock in the out directory is the only place
    that catches it regardless of how the runner was invoked."""
    from seedvii.runner import OutDirLock
    with OutDirLock(str(tmp_path)):
        with pytest.raises(RuntimeError, match="already running"):
            with OutDirLock(str(tmp_path)):
                pass


def test_out_dir_lock_is_released_on_exit(tmp_path):
    from seedvii.runner import OutDirLock
    with OutDirLock(str(tmp_path)):
        pass
    with OutDirLock(str(tmp_path)):        # must not raise
        pass


def test_out_dir_lock_reclaims_a_stale_lock(tmp_path):
    """A killed run leaves its lock behind. Refusing forever would mean every
    Ctrl-C needs manual cleanup, so a lock whose pid is gone is reclaimed."""
    from seedvii.runner import OutDirLock
    (tmp_path / ".runner.lock").write_text("999999999\n")   # pid that cannot exist
    with OutDirLock(str(tmp_path)):
        pass


def test_out_dir_lock_can_be_overridden(tmp_path):
    from seedvii.runner import OutDirLock
    with OutDirLock(str(tmp_path)):
        with OutDirLock(str(tmp_path), allow_concurrent=True):
            pass


def _paired_jobs(n_folds=240):
    return enumerate_jobs(
        cells=["S3p", "S4"],
        methods_per_cell={"S3p": ["maet_at"], "S4": ["maet_at"]},
        seeds=[0], normalizers=["fit_train"], modality="eeg",
        n_folds={("S3p", 0): n_folds, ("S4", 0): n_folds})


def test_job_order_interleaves_cells_so_a_partial_run_is_pairable():
    """Cell-outermost ordering runs all 4320 S3p jobs before any S4 job, so a
    half-finished run holds zero S4 rows and the primary endpoint -- a paired
    S3p-minus-S4 contrast -- cannot be computed at all until the very end."""
    jobs = _paired_jobs()
    for k in (36, 360, 3600):
        pre = jobs[:k]
        s3p = {j.fold_pos for j in pre if j.cell == "S3p"}
        s4 = {j.fold_pos for j in pre if j.cell == "S4"}
        assert s3p and s4, f"prefix of {k} jobs covers only one cell"
        assert len(s3p ^ s4) <= 1, \
            f"prefix of {k} jobs: fold coverage differs across cells by {len(s3p ^ s4)}"


def test_interleaving_does_not_change_the_job_set():
    """Reordering must not add, drop or duplicate work."""
    jobs = _paired_jobs()
    assert len(jobs) == 2 * 240 * 18
    assert len(set(jobs)) == len(jobs)
    assert sum(1 for j in jobs if j.cell == "S3p") == 240 * 18


def test_a_reduced_round_run_is_resumable_by_the_full_run(synthetic_ds):
    """--rounds help text promises this: because rounds are a prefix, the fold
    keys of a 4-round screen are a strict subset of the 12-round sweep's, so the
    full run skips the cheap rows instead of recomputing them."""
    from seedvii.splits import build_folds
    short = {f.key for f in build_folds(synthetic_ds, "S4", seed=0, n_rounds=4)}
    full = {f.key for f in build_folds(synthetic_ds, "S4", seed=0)}
    assert len(short) == 4 * 20 and len(full) == 12 * 20
    assert short < full, "a 4-round screen would be recomputed by the full run"


def test_uneven_fold_counts_do_not_break_interleaving():
    """S3 has 20 folds, S4 has 240. The short cell must simply run out."""
    jobs = enumerate_jobs(
        cells=["S3", "S4"],
        methods_per_cell={"S3": ["knn"], "S4": ["maet_at"]},
        seeds=[0], normalizers=["fit_train"], modality="eeg",
        n_folds={("S3", 0): 20, ("S4", 0): 240})
    assert sum(1 for j in jobs if j.cell == "S3") == 20 * 1        # knn: 1 hp
    assert sum(1 for j in jobs if j.cell == "S4") == 240 * 18
    assert {j.cell for j in jobs[:20]} == {"S3", "S4"}


def test_every_job_setting_reaches_the_train_config():
    """A flag that reaches Job.id but not TrainConfig makes rows look distinct while
    the setting is inert -- the experiment silently measures the default.

    That happened twice: eye_dims attached to build_folds instead of enumerate_jobs,
    and drop_rate/drop_path_rate never copied into TrainConfig at all. This asserts
    the property generically, so the next flag added to Job is covered for free.
    """
    from dataclasses import fields
    from types import SimpleNamespace

    from seedvii.runner import config_for_job
    from seedvii.train import TrainConfig

    # Every shared field is set AWAY from its default here. A field left at its
    # default would make the equality assertion below pass trivially even when
    # config_for_job never copies it -- which is precisely the bug being guarded.
    job = Job("S3", 0, 0, "maet", 0, "per_session", "eye",
              n_val_subjects=1, eye_dims="nopupil", phases=2, prompt=True,
              drop_rate=0.3, drop_path_rate=0.1,
              select_metric="final", lr_schedule="constant", warmup_epochs=3,
              fusion_readout="pooled", domain_readout="pooled",
              fusion_norm=True, aux_loss_weight=0.4,
              modality_dropout=0.15, tta="bn", grad_clip=0.0,
              maet_semantics="paper", domain_training="readme_epoch",
              weight_decay_scope="all", loss_weighting="clip",
              mixup_alpha=0.3, input_noise=0.05, channel_dropout=0.1,
              fusion_mode="bilinear", min_intensity=0.5,
              intensity_scope="train", max_epochs=15,
              schedule_epochs=30,
              spatial_prior="rgnn", spatial_delta=0.09, token_axis="band",
              eye_mode="late", distill="eye", distill_conf=True,
              stim_disentangle=True, sd_mode="detach", align="coral",
              rgnn_l1=1e-3, rgnn_delta=0.09, hcnn_band=3,
              window_select="spread7:last7")
    args = SimpleNamespace(max_epochs=7, schedule_epochs=11,
                           patience=3, select_metric="accuracy",
                           data_dir="/nonexistent")
    cfg = config_for_job(job, args, device="cpu")

    shared = {f.name for f in fields(Job)} & {f.name for f in fields(TrainConfig)}
    assert shared >= {"normalizer", "modality", "phases", "drop_rate", "drop_path_rate",
                      "fusion_readout", "domain_readout", "fusion_norm",
                      "aux_loss_weight", "modality_dropout", "tta", "grad_clip",
                      "maet_semantics", "domain_training",
                      "weight_decay_scope"}, shared
    defaults = {f.name: f.default for f in fields(Job)}
    for name in sorted(shared):
        assert getattr(job, name) != defaults[name], \
            f"{name} is at its default in this fixture, so propagation is untested"
    for name in sorted(shared):
        assert getattr(cfg, name) == getattr(job, name), \
            f"{name} is on both Job and TrainConfig but did not propagate"
    # max_epochs and schedule_epochs used to be run-wide, taken from args and
    # therefore absent from job_id -- so a 15-epoch run resumed into a 50-epoch
    # directory matched every existing id and was skipped as done. They are Job
    # fields now, and the Job must win over args (7 and 11 here) or the id and
    # the setting would disagree again.
    assert cfg.max_epochs == 15 and cfg.schedule_epochs == 30
    assert cfg.patience == 3      # still run-wide, from args


def test_the_training_horizon_is_part_of_the_job_id():
    """It was not, and the consequence was worse than a mislabelled row: a
    15-epoch run resumed into a 50-epoch directory would have matched every
    existing job_id, been skipped as already done, and returned the old
    numbers with nothing raising. It also made read_arm report two genuinely
    different arms as 'identical configurations'."""
    kw = dict(cell="S3", seed=0, method="maet", hp_pos=0, fold_pos=0,
              normalizer="per_session", modality="eeg")
    base = Job(**kw)
    short = Job(**kw, max_epochs=15, schedule_epochs=15)
    assert base.id("f") != short.id("f")
    assert short.id("f").endswith("|me15")


def test_the_default_horizon_leaves_every_existing_id_unchanged():
    """Suffixes are appended only when non-default, so rows already on disk
    keep their ids and resume still works across the upgrade."""
    kw = dict(cell="S3", seed=0, method="maet", hp_pos=0, fold_pos=0,
              normalizer="per_session", modality="eeg")
    assert Job(**kw).id("f") == "S3|0|f|maet|d32_lr3e-05_wd0.0001|per_session|eeg"


def test_a_schedule_horizon_differing_from_max_epochs_is_recorded():
    kw = dict(cell="S3", seed=0, method="maet", hp_pos=0, fold_pos=0,
              normalizer="per_session", modality="eeg")
    j = Job(**kw, max_epochs=50, schedule_epochs=200)
    assert "|me50" in j.id("f") and "|se200" in j.id("f")


def test_schedule_equal_to_max_adds_no_second_suffix():
    kw = dict(cell="S3", seed=0, method="maet", hp_pos=0, fold_pos=0,
              normalizer="per_session", modality="eeg")
    assert Job(**kw, max_epochs=15, schedule_epochs=15).id("f").count("|se") == 0


def test_the_feature_set_is_part_of_the_job_id():
    """--feature existed for a long time and did NOT reach job_id, which is the
    same defect the training horizon had: a run on recomputed features resumed
    into a released-feature directory would have matched every existing id, been
    skipped as already done, and reported the old numbers under the new flag.
    """
    base = Job("S3", 0, 0, "maet", 0, "per_session", "eeg")
    other = Job("S3", 0, 0, "maet", 0, "per_session", "eeg", feature="de800")
    assert "|f" not in base.id("S3_s01_-"), "the default must not change any id"
    assert "|fde800" in other.id("S3_s01_-")
    assert base.id("S3_s01_-") != other.id("S3_s01_-")


def test_enumerate_jobs_propagates_the_feature_set():
    from seedvii.runner import enumerate_jobs

    jobs = enumerate_jobs(cells=["S3"], methods_per_cell={"S3": ["knn"]},
                          seeds=[0], normalizers=["per_session"], modality="eeg",
                          n_folds={("S3", 0): 2}, feature="de800")
    assert jobs and all(j.feature == "de800" for j in jobs)


def test_hp_positions_narrows_the_sweep_without_changing_any_id():
    """A screen fixes the configuration to cost 18x less. hp_pos already enters
    job_id through hp_key, so the narrowed run must produce a SUBSET of the full
    sweep's ids -- otherwise a later full sweep would redo the screen's work
    under different names instead of just filling in the rest."""
    from seedvii.runner import enumerate_jobs

    kw = dict(cells=["S3"], methods_per_cell={"S3": ["maet"]}, seeds=[0],
              normalizers=["per_session"], modality="eeg", n_folds={("S3", 0): 3})
    full = enumerate_jobs(**kw)
    screen = enumerate_jobs(**kw, hp_positions=[4])

    assert len(full) == 3 * 18
    assert len(screen) == 3
    assert {j.hp_pos for j in screen} == {4}
    full_ids = {j.id("k") for j in full}
    assert {j.id("k") for j in screen} <= full_ids


def test_an_out_of_range_hp_position_is_refused(synthetic_ds, tmp_path):
    """Silently clamping or ignoring it would run the wrong configuration under
    a job_id that names the right one."""
    from seedvii import runner

    with pytest.raises(SystemExit):
        runner.main(["--data-dir", str(synthetic_ds), "--out", str(tmp_path / "o"),
                     "--cells", "S3", "--methods", "maet",
                     "--hp-positions", "99", "--dry-run"])
