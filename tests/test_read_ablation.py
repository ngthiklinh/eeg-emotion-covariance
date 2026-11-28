"""The ablation table, read in one pass.

Seven arms against two references is fourteen paired comparisons; typed out by
hand as fourteen read_arm calls they arrive in fourteen separate outputs, and
the last time numbers for one table came from more than one pass they disagreed
in the second decimal and a draft carried both.  So the table is one program,
and these tests pin the three things that could make it lie: a row that is its
own reference must not report a zero difference as if it were a measurement, a
directory still being written must be refused rather than averaged, and a
missing reference must stop the table rather than shift it.
"""
import importlib.util
import json
import os
import random

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "read_ablation.py")


@pytest.fixture(scope="module")
def rb():
    spec = importlib.util.spec_from_file_location("read_ablation", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _arm(root, name, mean, offsets, seeds=(0, 1, 2), skip_seeds_for=()):
    """One results directory: 20 subjects, three seeds, one configuration."""
    d = os.path.join(root, "results", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w.jsonl"), "w") as fh:
        for s, off in zip(range(1, 21), offsets):
            for seed in seeds:
                if s in skip_seeds_for and seed != seeds[0]:
                    continue
                jid = f"S3|{seed}|{s}|maet|d64_lr0.0003_wd0.1|per_session|eeg|mspaper"
                fh.write(json.dumps({"cell": "S3", "seed": seed, "job_id": jid,
                                     "test_subject": s,
                                     "accuracy": (mean + off) / 100.0}) + "\n")


def _offsets(seed=0):
    rng = random.Random(seed)
    return [rng.gauss(0, 5.3) for _ in range(20)]


def _full_table(root, **kw):
    off = _offsets()
    _arm(root, "base9", 42.07, off)
    _arm(root, "cov9", 56.37, off)
    _arm(root, "cov9offdiag", 54.0, off, **kw)
    _arm(root, "cov9nolog", 48.0, off)
    for i, m in enumerate((40.0, 41.0, 43.0, 47.0, 50.0), start=1):
        _arm(root, f"cov9b{i}", m, off)
    _arm(root, "cov9shuf", 22.99, off)


def test_every_arm_gets_a_row_against_both_references(rb, tmp_path, capsys):
    _full_table(str(tmp_path))
    assert rb.main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for label, _ in rb.ARMS:
        assert label in out
    # The same subject offsets on both sides, so the difference is the gap in
    # the means and pairing makes it decisive.
    line = [l for l in out.splitlines() if "relations only" in l][0]
    assert "+11.93" in line and "20/20" in line


def test_a_reference_row_shows_no_difference_against_itself(rb, tmp_path, capsys):
    _full_table(str(tmp_path))
    rb.main(["--root", str(tmp_path)])
    out = capsys.readouterr().out
    de = [l for l in out.splitlines() if "DE, the released feature" in l][0]
    full = [l for l in out.splitlines() if "covariance, full" in l][0]
    assert de.count("--") == 1 and full.count("--") == 1


def test_a_directory_still_being_written_is_refused(rb, tmp_path, capsys):
    _full_table(str(tmp_path), skip_seeds_for={19, 20})
    assert rb.main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "UNEVEN SEEDS" in out
    assert "cov9offdiag" in out
    # refused means absent from the table, not quietly averaged over one seed
    assert not [l for l in out.splitlines()
                if l.strip().startswith("relations only")]


def test_allow_uneven_puts_the_row_back_and_says_which_seeds(rb, tmp_path, capsys):
    _full_table(str(tmp_path), skip_seeds_for={19, 20})
    assert rb.main(["--root", str(tmp_path), "--allow-uneven"]) == 0
    out = capsys.readouterr().out
    assert [l for l in out.splitlines() if l.strip().startswith("relations only")]
    assert "seeds 0,1,2" in out


def test_a_missing_reference_stops_the_table(rb, tmp_path, capsys):
    off = _offsets()
    _arm(str(tmp_path), "cov9", 56.37, off)
    _arm(str(tmp_path), "cov9offdiag", 54.0, off)
    assert rb.main(["--root", str(tmp_path)]) == 1
    assert "both reference arms are needed" in capsys.readouterr().out


def test_an_absent_arm_is_named_rather_than_skipped_silently(rb, tmp_path, capsys):
    off = _offsets()
    _arm(str(tmp_path), "base9", 42.07, off)
    _arm(str(tmp_path), "cov9", 56.37, off)
    assert rb.main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "results/cov9b3: no such directory" in out


def test_a_six_seed_reference_against_three_seed_rows_is_refused(rb, tmp_path, capsys):
    """base9 carries six seeds from the distillation round; every covariance arm
    carries three.  Reading them side by side puts a quieter estimate in the
    column everything else is compared against, and the first version of this
    table did exactly that -- it printed the two seed sets underneath and
    computed the differences anyway."""
    off = _offsets()
    _full_table(str(tmp_path))
    _arm(str(tmp_path), "base9", 42.07, off, seeds=(0, 1, 2, 3, 4, 5))
    assert rb.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "UNEVEN SEEDS ACROSS THE TABLE" in out
    assert "--seeds 0,1,2" in out


def test_the_shared_seeds_repair_the_table(rb, tmp_path, capsys):
    off = _offsets()
    _full_table(str(tmp_path))
    _arm(str(tmp_path), "base9", 42.07, off, seeds=(0, 1, 2, 3, 4, 5))
    assert rb.main(["--root", str(tmp_path), "--seeds", "0,1,2"]) == 0
    out = capsys.readouterr().out
    assert "UNEVEN" not in out
    assert "seeds 0,1,2" in out.splitlines()[1]


def test_allow_uneven_reads_the_mixed_table_anyway(rb, tmp_path, capsys):
    off = _offsets()
    _full_table(str(tmp_path))
    _arm(str(tmp_path), "base9", 42.07, off, seeds=(0, 1, 2, 3, 4, 5))
    assert rb.main(["--root", str(tmp_path), "--allow-uneven"]) == 0
    assert "covariance, full" in capsys.readouterr().out
