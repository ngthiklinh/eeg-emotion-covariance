"""Paired arm-vs-arm comparison.

read_repro.py prints two independent means with unpaired sds.  Every arm in this
project shares subjects, seed and splits, so the between-subject variance
(sd ~5.3) is common to both sides and cancels under pairing -- an effect that
looks marginal unpaired can be decisive paired, and vice versa.
"""
import importlib.util
import json
import os
import random

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "read.py")


@pytest.fixture(scope="module")
def ra():
    spec = importlib.util.spec_from_file_location("read_arm", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d, per_subject, cell="S3"):
    d.mkdir(parents=True, exist_ok=True)
    rows = [dict(cell=cell, method="maet_at", normalizer="per_session", modality="eeg",
                 test_subject=s, accuracy=v / 100.0,
                 hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4})
            for s, v in per_subject.items()]
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return str(d)


def _base(n=20, seed=0):
    rng = random.Random(seed)
    return {s: 30 + rng.gauss(0, 5.3) for s in range(1, n + 1)}


def test_load_averages_over_the_grid_within_subject(ra, tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    rows = [dict(cell="S3", accuracy=a, test_subject=1) for a in (0.20, 0.40)]
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    got = ra.arm_load(str(d), "S3", "accuracy")
    assert len(got) == 1, "one configuration in, one out"
    assert next(iter(got.values())) == {1: pytest.approx(30.0)}


def test_load_skips_error_rows_and_other_cells(ra, tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"job_id": "x", "error": "boom", "cell": "S3", "test_subject": 1},
        {"cell": "S2", "accuracy": 0.9, "test_subject": 1},
        {"cell": "S3", "accuracy": 0.3, "test_subject": 1},
    ]))
    got = ra.arm_load(str(d), "S3", "accuracy")
    assert len(got) == 1, "one configuration in, one out"
    assert next(iter(got.values())) == {1: pytest.approx(30.0)}


def test_a_consistent_small_effect_is_detected_despite_large_subject_spread(ra, tmp_path, capsys):
    """The real case: +1.44 pp against a between-subject sd of 5.3."""
    base = _base()
    a = _write(tmp_path / "a", base)
    b = _write(tmp_path / "b", {s: v + 1.44 for s, v in base.items()})
    assert ra.arm_main.__globals__  # module loaded
    import sys
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0
    assert "+1.44 pp" in out
    assert "subjects improved      20/20" in out
    assert "ESTABLISHED" in out and "helps" in out


def test_a_null_effect_reports_a_ci_spanning_zero(ra, tmp_path, capsys):
    import sys
    rng = random.Random(7)
    base = _base()
    a = _write(tmp_path / "a", base)
    b = _write(tmp_path / "b", {s: v + rng.gauss(0, 2.0) for s, v in base.items()})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    try:
        ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "NOT ESTABLISHED" in out or "MARGINAL" in out or "HURTS" in out


def test_a_harmful_arm_is_reported_as_such(ra, tmp_path, capsys):
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)
    b = _write(tmp_path / "b", {s: v - 3.0 for s, v in base.items()})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    try:
        ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "-3.00 pp" in out and "HURTS" in out


def test_incomplete_pairing_is_refused(ra, tmp_path, capsys):
    """Same discipline as read_repro: a short arm is unreadable, not 'preliminary'."""
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)
    b = _write(tmp_path / "b", {s: v for s, v in list(base.items())[:12]})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 1
    assert "INCOMPLETE -- 12/20 paired subjects" in out
    assert "paired difference" not in out


def test_disagreement_between_ci_and_wilcoxon_is_reported_as_marginal(ra, tmp_path, capsys):
    """A few subjects with large differences can clear the bootstrap CI while
    most subjects barely move, leaving the signed-rank test non-significant.
    Reporting only the CI called exactly that case "the arm helps"."""
    import sys
    base = _base()
    # 3 subjects gain a lot, 17 are a coin flip near zero.
    rng = random.Random(3)
    delta = {s: (9.0 if s <= 3 else rng.choice([-0.15, 0.15])) for s in base}
    a = _write(tmp_path / "a", base)
    b = _write(tmp_path / "b", {s: v + delta[s] for s, v in base.items()})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    try:
        ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "MARGINAL" in out and "DISAGREE" in out
    assert "ESTABLISHED: " not in out


def _write_methods(d, per_subject, method, cell="S3"):
    d.mkdir(parents=True, exist_ok=True)
    rows = [dict(cell=cell, method=method, normalizer="per_session", modality="eeg",
                 test_subject=s, accuracy=v / 100.0,
                 hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4})
            for s, v in per_subject.items()]
    with open(d / f"w_{method}.jsonl", "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows))
    return str(d)


def test_a_directory_with_two_methods_is_refused(ra, tmp_path, capsys):
    """results/vaswani holds both vaswani and vaswani_at. Averaging them gave
    29.72 against read_repro's 29.95 -- the mean of two different methods, which
    is neither of them."""
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)
    d = tmp_path / "b"
    _write_methods(d, base, "vaswani")
    _write_methods(d, {s: v - 0.5 for s, v in base.items()}, "vaswani_at")
    argv = sys.argv
    sys.argv = ["read_arm", a, str(d), "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 1
    assert "holds 2 configurations" in out and "vaswani_at" in out
    assert "paired difference" not in out


def test_method_filter_resolves_the_mix(ra, tmp_path, capsys):
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)
    d = tmp_path / "b"
    _write_methods(d, {s: v + 2.0 for s, v in base.items()}, "vaswani")
    _write_methods(d, {s: v - 9.0 for s, v in base.items()}, "vaswani_at")
    argv = sys.argv
    sys.argv = ["read_arm", a, str(d), "--cell", "S3", "--method", "vaswani"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0
    assert "+2.00 pp" in out, out


def test_a_method_the_directory_lacks_is_named_in_the_output(ra, tmp_path, capsys):
    """`--method maet_at` against two directories holding only `maet` used to
    compare maet to maet and say nothing. Resolving to the single method it has
    is right -- a cross-method comparison can only name one side -- but the
    output must say which method it actually read, or the caller believes the
    number describes the arm they typed."""
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)                              # method maet_at
    d = tmp_path / "b"
    _write_methods(d, {s: v + 1.0 for s, v in base.items()}, "maet")
    argv = sys.argv
    sys.argv = ["read_arm", a, str(d), "--cell", "S3", "--method", "vaswani"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0
    assert "maet_at" in out and "maet /" in out
    assert "holds no 'vaswani'" in out, out


def test_resolved_method_is_printed_even_without_the_flag(ra, tmp_path, capsys):
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)
    b = _write(tmp_path / "b", {s: v + 1.0 for s, v in base.items()})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0
    assert "maet_at" in out
    assert "holds no" not in out, "no flag was passed, so nothing was substituted"
    # Two directories with the SAME configuration is itself worth saying: the
    # difference between them can only be seed or run-to-run noise.
    assert "identical configurations" in out


def test_ambiguous_directory_names_the_rejected_flag(ra, tmp_path, capsys):
    import sys
    base = _base()
    a = _write(tmp_path / "a", base)
    d = tmp_path / "b"
    _write_methods(d, base, "vaswani")
    _write_methods(d, base, "vaswani_at")
    argv = sys.argv
    sys.argv = ["read_arm", a, str(d), "--cell", "S3", "--method", "maet_at"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 1
    assert "not 'maet_at'" in out, out


def _write_pc(d, per_subject, method="maet"):
    """Rows carrying per_class_acc, from which 'balanced' is derived."""
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, v in per_subject.items():
        pc = [(v + i - 3) / 100.0 for i in range(7)]      # mean == v/100
        rows.append(dict(cell="S3", method=method, normalizer="per_session",
                         modality="eeg", test_subject=s, accuracy=v / 100.0,
                         macro_f1=(v - 2) / 100.0, per_class_acc=pc,
                         hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4}))
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return str(d)


def test_balanced_is_derived_not_looked_up(ra, tmp_path, capsys):
    """`--metric balanced` used to report 'holds 0 methods: no rows' on a
    directory holding 360 complete rows, because balanced is computed from
    per_class_acc rather than stored. The error pointed at the directory when
    the problem was the metric."""
    import sys
    base = _base()
    a = _write_pc(tmp_path / "a", base)
    b = _write_pc(tmp_path / "b", {s: v + 2.0 for s, v in base.items()})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3", "--metric", "balanced"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "no rows" not in out
    assert "+2.00 pp" in out, out


def test_macro_f1_still_reads_from_the_stored_field(ra, tmp_path, capsys):
    import sys
    base = _base()
    a = _write_pc(tmp_path / "a", base)
    b = _write_pc(tmp_path / "b", {s: v + 5.0 for s, v in base.items()})
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3", "--metric", "macro_f1"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    assert rc == 0
    assert "+5.00 pp" in capsys.readouterr().out


def test_an_unknown_metric_is_refused_at_the_command_line(ra, tmp_path):
    """argparse choices= turns a typo into an instant error instead of an
    empty-looking directory."""
    import sys
    base = _base()
    a, b = _write_pc(tmp_path / "a", base), _write_pc(tmp_path / "b", base)
    argv = sys.argv
    sys.argv = ["read_arm", a, b, "--cell", "S3", "--metric", "blanced"]
    try:
        with pytest.raises(SystemExit) as e:
            ra.arm_main()
        assert e.value.code == 2
    finally:
        sys.argv = argv


def test_two_arms_differing_only_in_a_flag_are_not_averaged(ra, tmp_path, capsys):
    """The fusion experiment: baseline and --fusion-readout pooled are both
    method 'maet' and both land in one directory if you let them. Grouping by
    method would report their average, which is neither arm."""
    import sys
    base = _base()
    d = tmp_path / "a"
    d.mkdir(parents=True)
    rows = []
    for flag, bump in (("", 0.0), ("|fr", 6.0)):
        for s, v in base.items():
            rows.append(dict(
                cell="S3", method="maet", normalizer="per_session", modality="both",
                test_subject=s, accuracy=(v + bump) / 100.0,
                job_id=f"S3|0|S3_s{s:02d}_-|maet|d32_lr3e-05_wd0.0001|per_session|both{flag}",
                hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4}))
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    other = _write(tmp_path / "b", base)
    argv = sys.argv
    sys.argv = ["read_arm", other, str(d), "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "holds 2 configurations" in out
    assert "+3.00 pp" not in out, "the average of the two arms must never be printed"


def test_seed_and_hyper_parameters_do_not_split_an_arm(ra, tmp_path, capsys):
    """Averaging over the grid and over seeds IS the reporting protocol, so
    those must not create separate configurations."""
    import sys
    base = _base()
    d = tmp_path / "a"
    d.mkdir(parents=True)
    rows = []
    for seed in (0, 1):
        for cfg, hp in enumerate(("d32_lr3e-05_wd0.0001", "d64_lr0.0003_wd0.1")):
            for s, v in base.items():
                rows.append(dict(
                    cell="S3", method="maet", normalizer="per_session", modality="both",
                    test_subject=s, accuracy=v / 100.0,
                    job_id=f"S3|{seed}|S3_s{s:02d}_-|maet|{hp}|per_session|both",
                    hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4 + cfg * 1e-9}))
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert len(ra.arm_load(str(d), "S3", "accuracy")) == 1


def test_arms_differing_in_three_ways_are_refused_a_causal_verdict(ra, tmp_path, capsys):
    """The real failure: rp_base (maet / paper / eeg) against fus_pooled_nopupil
    (maet_at / repo / both) printed "ESTABLISHED: the arm helps" for +2.88 pp,
    and the gain was read as the value of adding eye data. Three things differed."""
    import sys
    base = _base()
    da, db = tmp_path / "a", tmp_path / "b"
    for d, jid, bump in (
        (da, "S3|0|S3_s{s:02d}_-|maet|d32_lr3e-05_wd0.0001|per_session|eeg|mspaper", 0.0),
        (db, "S3|0|S3_s{s:02d}_-|maet_at|d32_lr3e-05_wd0.0001|per_session|both|enopupil", 2.9),
    ):
        d.mkdir(parents=True)
        rows = [dict(cell="S3", method=jid.split("|")[3], test_subject=s,
                     accuracy=(v + bump) / 100.0, job_id=jid.format(s=s),
                     hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4})
                for s, v in base.items()]
        (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    argv = sys.argv
    sys.argv = ["read_arm", str(da), str(db), "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "CONFOUNDED" in out
    assert "method (maet -> maet_at)" in out
    assert "modality (eeg -> both)" in out
    assert "ESTABLISHED" not in out, "a causal verdict must not survive confounding"


def test_arms_differing_in_exactly_one_way_still_get_a_verdict(ra, tmp_path, capsys):
    import sys
    base = _base()
    da, db = tmp_path / "a", tmp_path / "b"
    for d, jid, bump in (
        (da, "S3|0|S3_s{s:02d}_-|maet_at|d32_lr3e-05_wd0.0001|per_session|both|enopupil", 0.0),
        (db, "S3|0|S3_s{s:02d}_-|maet_at|d32_lr3e-05_wd0.0001|per_session|both|enopupil|frpooled", 4.0),
    ):
        d.mkdir(parents=True)
        rows = [dict(cell="S3", method="maet_at", test_subject=s,
                     accuracy=(v + bump) / 100.0, job_id=jid.format(s=s),
                     hp={"embed_dim": 32, "lr": 3e-5, "weight_decay": 1e-4})
                for s, v in base.items()]
        (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    argv = sys.argv
    sys.argv = ["read_arm", str(da), str(db), "--cell", "S3"]
    try:
        rc = ra.arm_main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "CONFOUNDED" not in out
    assert "ESTABLISHED" in out and "+4.00 pp" in out


def test_one_dimension_changing_value_is_one_difference():
    """de256 vs de800 is identical but for the transform length. A set
    difference over suffixes counted that as two changes and printed CONFOUNDED
    over the cleanest comparison in the project."""
    from seedvii.arms import arm_diff

    a = ("maet", "per_session", "eeg", "me15", "fde256", "mspaper")
    b = ("maet", "per_session", "eeg", "me15", "fde800", "mspaper")
    assert arm_diff(a, b) == ["f (de256 -> de800)"]


def test_an_all_letter_value_changing_is_one_difference():
    """eg_late vs eg_gate differ only in --eye-mode. Reading the leading
    letters as the code made 'emlate' and 'emgate' two codes and printed
    CONFOUNDED over the experiment's causal comparison."""
    from seedvii.arms import arm_diff

    a = ("vaswani", "per_session", "both", "enopupil", "fde800lds", "emlate")
    b = ("vaswani", "per_session", "both", "enopupil", "fde800lds", "emgate")
    assert arm_diff(a, b) == ["em (late -> gate)"]


def _every_suffix_job():
    from seedvii.config import GRAD_CLIP, MAX_EPOCHS, N_VAL_SUBJECTS, WARMUP_EPOCHS
    from seedvii.runner import Job

    return Job("S3", 0, 0, "vaswani", 0, "per_session", "both",
               n_val_subjects=N_VAL_SUBJECTS + 1, eye_dims="nopupil", phases=2,
               prompt=True, drop_rate=0.1, lr_schedule="constant",
               warmup_epochs=WARMUP_EPOCHS + 1, select_metric="accuracy",
               fusion_readout="pooled", domain_readout="pooled", fusion_norm=True,
               fusion_mode="gated", min_intensity=0.5, max_epochs=MAX_EPOCHS + 1,
               schedule_epochs=MAX_EPOCHS + 2, feature="de800lds", eye_mode="gate",
               spatial_prior="rgnn", token_axis="band", aux_loss_weight=0.1,
               modality_dropout=0.3, tta="bn", grad_clip=GRAD_CLIP + 1,
               maet_semantics="paper", domain_training="readme_epoch",
               weight_decay_scope="all", loss_weighting="clip", mixup_alpha=0.2,
               input_noise=0.1, channel_dropout=0.1, distill="eye", distill_conf=True,
               stim_disentangle=True, sd_mode="detach", align="coral",
               dataset="faced")


def test_suffix_codes_match_what_the_runner_emits():
    """Every suffix a real Job.id writes parses to its own code: none merges
    with another, and the code list neither lacks nor invents one."""
    from seedvii.arms import SUFFIX_CODES, _by_code

    suffixes = _every_suffix_job().id("f0").split("|")[7:]
    codes = _by_code(suffixes)
    assert len(codes) == len(suffixes)
    assert set(codes) == set(SUFFIX_CODES)


def test_every_choice_value_parses_to_its_own_code():
    """A choice value that starts with a longer code's letters would be read
    as that code. Walk every value the runner accepts for each suffix field."""
    import dataclasses

    from seedvii.arms import _by_code
    from seedvii.config import EYE_DIM_GROUPS

    choices = {
        "eye_dims": ("e", [v for v in EYE_DIM_GROUPS if v != "all"]),
        "lr_schedule": ("l", ["constant"]),
        "select_metric": ("s", ["accuracy", "final"]),
        "fusion_readout": ("fr", ["pooled"]),
        "domain_readout": ("dr", ["pooled"]),
        "fusion_mode": ("fm", ["gated", "bilinear"]),
        "tta": ("t", ["bn"]),
        "maet_semantics": ("ms", ["repo_readme", "paper"]),
        "domain_training": ("dt", ["readme_epoch"]),
        "weight_decay_scope": ("wd", ["all"]),
        "loss_weighting": ("lw", ["clip", "class", "clip_class"]),
        "eye_mode": ("em", ["late", "gate"]),
        "distill": ("kd", ["eye", "self"]),
        "sd_mode": ("sd", ["detach", "proto"]),
        "token_axis": ("ta", ["band"]),
        "feature": ("f", ["de800lds", "de256", "de800"]),
        "dataset": ("ds", ["faced", "emoeegmc"]),
    }
    base = _every_suffix_job()
    for field, (code, values) in choices.items():
        for v in values:
            suffixes = dataclasses.replace(base, **{field: v}).id("f0").split("|")[7:]
            assert _by_code(suffixes)[code] == v, (field, v)


@pytest.mark.parametrize("name", ["rgnn_de", "norm_de", "mean_de"])
def test_runner_refuses_a_feature_name_that_reads_back_as_another_flag(name, capsys):
    from seedvii import runner

    with pytest.raises(SystemExit):
        runner.main(["--data-dir", "/nonexistent", "--feature", name, "--dry-run"])
    assert "reads back as a different flag" in capsys.readouterr().err


def test_a_flag_appearing_is_still_one_difference():
    from seedvii.arms import arm_diff

    a = ("maet", "per_session", "eeg", "mspaper")
    b = ("maet", "per_session", "eeg", "me15", "mspaper")
    assert arm_diff(a, b) == ["+me15"]


def test_genuinely_confounded_arms_still_report_every_difference():
    """The guard exists because a three-way difference was once read as a
    causal result; narrowing the value case must not weaken it."""
    from seedvii.arms import arm_diff

    a = ("maet", "per_session", "eeg", "mspaper")
    b = ("maet_at", "per_subject", "both", "me15", "msrepo")
    d = arm_diff(a, b)
    assert len(d) > 1
    assert any("method" in x for x in d) and any("modality" in x for x in d)


def test_an_all_letter_flag_compares_against_its_own_absence():
    from seedvii.arms import arm_diff

    a = ("maet", "per_session", "eeg", "mspaper")
    b = ("maet", "per_session", "eeg")
    assert arm_diff(a, b) == ["-mspaper"]


def test_two_fallback_fields_that_share_a_value_do_not_merge():
    """arm_key's fallback path returns typed values, and two different fields
    can both be False. Keying those by value would make a genuine difference
    invisible -- the opposite failure to the one this grouping fixes."""
    from seedvii.arms import arm_diff

    a = ("maet", "per_session", "eeg", False, True)
    b = ("maet", "per_session", "eeg", True, False)
    assert len(arm_diff(a, b)) == 2


def _write_seeded(d, per_subject, seeds, hp="d64_lr3e-05_wd0.0001", cell="S3"):
    """Rows carrying real job_ids, so the seed axis exists to be filtered."""
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, v in per_subject.items():
        for seed in seeds:
            rows.append(dict(cell=cell, seed=seed, test_subject=s,
                             job_id=f"{cell}|{seed}|{s}|maet|{hp}|per_session|eeg",
                             accuracy=v / 100.0))
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return str(d)


def test_an_arm_with_more_seeds_is_refused_and_the_repair_is_named(ra, tmp_path, capsys):
    base = _base()
    a = _write_seeded(tmp_path / "six", base, seeds=(0, 1, 2, 3, 4, 5))
    b = _write_seeded(tmp_path / "three", {k: v + 3 for k, v in base.items()},
                      seeds=(0, 1, 2))
    import sys
    sys.argv = ["read_arm", a, b, "--cell", "S3"]
    assert ra.arm_main() == 1
    out = capsys.readouterr().out
    assert "UNEVEN SEEDS" in out
    assert "--seeds 0,1,2" in out


def test_the_seed_filter_makes_the_two_arms_comparable(ra, tmp_path, capsys):
    base = _base()
    a = _write_seeded(tmp_path / "six", base, seeds=(0, 1, 2, 3, 4, 5))
    b = _write_seeded(tmp_path / "three", {k: v + 3 for k, v in base.items()},
                      seeds=(0, 1, 2))
    import sys
    sys.argv = ["read_arm", a, b, "--cell", "S3", "--seeds", "0,1,2"]
    assert ra.arm_main() == 0
    out = capsys.readouterr().out
    assert "UNEVEN" not in out
    assert "seeds 0,1,2" in out
    assert "+3.00 pp" in out


def test_a_seed_no_arm_holds_leaves_nothing_to_read(ra, tmp_path, capsys):
    base = _base()
    a = _write_seeded(tmp_path / "a", base, seeds=(0, 1, 2))
    b = _write_seeded(tmp_path / "b", base, seeds=(0, 1, 2))
    import sys
    sys.argv = ["read_arm", a, b, "--cell", "S3", "--seeds", "9"]
    assert ra.arm_main() == 1
    assert "holds no rows" in capsys.readouterr().out
