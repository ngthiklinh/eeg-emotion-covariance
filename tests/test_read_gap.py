"""The S3'-S4 gap: the project's primary endpoint.

read_gap grouped rows by method alone. A results directory that also held a
leftover partial run under a different normaliser therefore averaged two
configurations into one headline number -- which is what happened on
results/xstim: 8,640 rows of per_session/paper plus 789 rows of
per_subject/repo from an earlier aborted run.
"""
import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "read.py")


@pytest.fixture(scope="module")
def rg():
    spec = importlib.util.spec_from_file_location("read_gap", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(d, cell, acc, n_subj=20, rounds=(0, 1), norm="per_session",
          semantics="paper", n_cfg=2):
    out = []
    for s in range(1, n_subj + 1):
        for r in rounds:
            for c in range(n_cfg):
                out.append(dict(cell=cell, method="maet", normalizer=norm,
                                modality="eeg", eye_dims="all",
                                maet_semantics=semantics, test_subject=s,
                                round=r, accuracy=acc + c * 1e-6,
                                best_val=0.5 + c * 0.01,
                                hp={"embed_dim": 32, "lr": 3e-5,
                                    "weight_decay": 1e-4 + c * 1e-9}))
    return out


def _write(tmp_path, rows):
    d = tmp_path / "xstim"
    d.mkdir(parents=True, exist_ok=True)
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return str(d)


def test_arm_key_separates_normalizer_and_semantics(rg):
    a = dict(method="maet", normalizer="per_session", modality="eeg",
             eye_dims="all", maet_semantics="paper")
    b = dict(a, normalizer="per_subject")
    c = dict(a, maet_semantics="repo")
    assert rg.arm_key(a) != rg.arm_key(b)
    assert rg.arm_key(a) != rg.arm_key(c)
    assert rg.arm_key(a) == rg.arm_key(dict(a))


def test_a_leftover_run_is_reported_separately_not_averaged_in(rg, tmp_path, capsys):
    """The real failure. The clean arm has a +10 pp gap; the contaminant has
    none. Averaging them would print something between the two, belonging to
    neither."""
    rows = _rows(tmp_path, "S3p", 0.33) + _rows(tmp_path, "S4", 0.23)
    rows += _rows(tmp_path, "S3p", 0.29, n_subj=6, rounds=(0,),
                  norm="per_subject", semantics="repo")
    rows += _rows(tmp_path, "S4", 0.29, n_subj=6, rounds=(0,),
                  norm="per_subject", semantics="repo")
    rg.gap_main(_write(tmp_path, rows))
    out = capsys.readouterr().out
    assert "holds 2 configurations" in out
    assert "per_session" in out and "per_subject" in out
    # The clean arm keeps its own, uncontaminated gap.
    assert "+10.00 pp" in out, out


def test_a_single_configuration_prints_no_warning(rg, tmp_path, capsys):
    rows = _rows(tmp_path, "S3p", 0.33) + _rows(tmp_path, "S4", 0.23)
    rg.gap_main(_write(tmp_path, rows))
    out = capsys.readouterr().out
    assert "configurations" not in out
    assert "+10.00 pp" in out


def test_round_completeness_is_computed_per_arm(rg, tmp_path, capsys):
    """A contaminant with only round 0 must not shrink the clean arm's usable
    rounds -- nor be declared readable on the clean arm's behalf."""
    rows = _rows(tmp_path, "S3p", 0.33, rounds=(0, 1, 2))
    rows += _rows(tmp_path, "S4", 0.23, rounds=(0, 1, 2))
    rows += _rows(tmp_path, "S3p", 0.29, n_subj=3, rounds=(0,),
                  norm="per_subject", semantics="repo")
    rg.gap_main(_write(tmp_path, rows))
    out = capsys.readouterr().out
    assert "complete rounds: [0, 1, 2]" in out
    assert "not readable" in out, "the one-cell contaminant must be refused"


def test_one_configuration_makes_both_estimators_agree(rg, tmp_path):
    """The signature of the bug this replaced. With a single configuration on
    disk there is nothing to select, so the grid mean and the inner-validation
    read must be the same number. The old code selected the best SEED per
    (subject, round) instead, threw away two thirds of the rows, and disagreed
    with select_arm on the same quantity -- which read as a mixed estimator in
    the paper rather than as a bug here."""
    import json

    rows = []
    for subject in range(1, 21):
        for rnd in range(12):
            for seed in range(3):
                for cell, acc in (("S3p", 0.50 + 0.01 * seed),
                                  ("S4", 0.40 + 0.01 * seed)):
                    rows.append({
                        "cell": cell, "test_subject": subject, "round": rnd,
                        "seed": seed, "accuracy": acc,
                        # validation deliberately anti-correlated with test, so
                        # selecting on it would move the answer if it selected
                        # anything it should not.
                        "best_val": 0.9 - 0.1 * seed,
                        "job_id": f"{cell}|{seed}|r{rnd}s{subject}|maet|cfgA"
                                  f"|per_session|eeg"})
    d = tmp_path / "arm"
    d.mkdir()
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    loaded = rg.gap_load(str(d))
    rounds = sorted(set(range(12)))
    cfg = rg.best_config(loaded, rounds)
    assert cfg == "cfgA"
    grid = rg.gap_per_subject(loaded, "S3p", rounds, "grid")
    sel = rg.gap_per_subject(loaded, "S3p", rounds, "innerval", cfg)
    assert grid == sel


def test_the_chosen_configuration_is_the_one_with_the_best_validation(rg, tmp_path):
    import json

    rows = []
    for subject in range(1, 21):
        for cfg, val, acc in (("cfgA", 0.30, 0.40), ("cfgB", 0.60, 0.55)):
            for cell in ("S3p", "S4"):
                rows.append({
                    "cell": cell, "test_subject": subject, "round": 0,
                    "seed": 0, "accuracy": acc, "best_val": val,
                    "job_id": f"{cell}|0|r0s{subject}|maet|{cfg}|per_session|eeg"})
    d = tmp_path / "arm"
    d.mkdir()
    (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    loaded = rg.gap_load(str(d))
    assert rg.best_config(loaded, [0]) == "cfgB"
    sel = rg.gap_per_subject(loaded, "S3p", [0], "innerval", "cfgB")
    assert all(abs(v - 55.0) < 1e-9 or abs(v - 0.55) < 1e-9 for v in sel.values())


def test_n_classes_sets_chance_and_floor(rg):
    """FACED is 9-way: chance and the retention floor are 11.11 %, not 14.29 %."""
    try:
        rg.set_chance(9)
        assert abs(rg.CHANCE - 100 / 9) < 1e-12 and abs(rg.FLOOR - 100 / 9) < 1e-12
    finally:
        rg.set_chance(7)
    assert abs(rg.CHANCE - 100 / 7) < 1e-12
