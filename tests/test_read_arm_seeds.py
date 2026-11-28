"""An arm still filling in seeds is not comparable, and must say so.

This is not hypothetical. On 2026-09-22 the matched-cell figures were read off a
covg directory whose seeds 1 and 2 were still being written: every subject had
rows, so nothing complained, and the per-subject means were taken over an
uneven number of seeds. The numbers reached a paper draft before the run was
checked. The uneven-CONFIGURATION guard could not see it, because the seed lives
in a different field of the job id.
"""
import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "read_arm.py")


@pytest.fixture(scope="module")
def ra():
    spec = importlib.util.spec_from_file_location("read_arm", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d, seeds_by_subject, acc=0.40):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w0.jsonl"), "w") as fh:
        for s, seeds in seeds_by_subject.items():
            for seed in seeds:
                fh.write(json.dumps({
                    "cell": "S3", "modality": "eeg", "method": "maet",
                    "normalizer": "per_session", "accuracy": acc,
                    "test_subject": s, "seed": seed,
                    "job_id": f"S3|{seed}|s{s}|maet|cfgA|per_session|eeg"}) + "\n")


def test_even_seeds_raise_nothing(ra, tmp_path):
    _write(str(tmp_path / "arm"), {s: [0, 1, 2] for s in range(1, 21)})
    _, seeds = ra.load(str(tmp_path / "arm"), "S3", "accuracy", with_seeds=True)
    assert ra.seed_problem(seeds[("maet", "per_session", "eeg")]) is None


def test_a_half_written_seed_is_caught(ra, tmp_path):
    """Seeds 1 and 2 landed for six subjects and not the rest."""
    by = {s: ([0, 1, 2] if s <= 6 else [0]) for s in range(1, 21)}
    _write(str(tmp_path / "arm"), by)
    _, seeds = ra.load(str(tmp_path / "arm"), "S3", "accuracy", with_seeds=True)
    p = ra.seed_problem(seeds[("maet", "per_session", "eeg")])
    assert p is not None and "seed" in p


def test_two_arms_at_different_seed_counts_are_caught(ra, tmp_path):
    _write(str(tmp_path / "a"), {s: [0] for s in range(1, 21)})
    _write(str(tmp_path / "b"), {s: [0, 1, 2] for s in range(1, 21)})
    _, sa = ra.load(str(tmp_path / "a"), "S3", "accuracy", with_seeds=True)
    _, sb = ra.load(str(tmp_path / "b"), "S3", "accuracy", with_seeds=True)
    ka = ("maet", "per_session", "eeg")
    assert ra.seed_problem(sa[ka]) is None and ra.seed_problem(sb[ka]) is None
    assert ra.modal_seeds(sa[ka]) != ra.modal_seeds(sb[ka])
