"""scripts/read_gap_metric.py: equal weight per class removes a gap that comes
only from the two cells holding the classes in different proportions."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import read_gap_metric as RG  # noqa: E402


def _row(cell, subj, conf):
    n = sum(map(sum, conf))
    return {"cell": cell, "round": 0, "seed": 0, "test_subject": subj,
            "accuracy": sum(conf[i][i] for i in range(2)) / n, "confusion": conf,
            "per_class_acc": [conf[i][i] / sum(conf[i]) for i in range(2)],
            "job_id": "a|0|k|maet|cfg"}


def _write(d, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "worker_000.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_balanced_gap_ignores_class_proportions(tmp_path):
    # Class 0 always right, class 1 always wrong; seen has more class 1.
    rows = []
    for s in range(1, 9):
        rows.append(_row("S3p", s, [[2, 0], [8, 0]]))
        rows.append(_row("S4", s, [[8, 0], [2, 0]]))
    _write(tmp_path / "de", rows)
    _write(tmp_path / "cov", rows)
    win = RG.read(str(tmp_path / "de"), str(tmp_path / "cov"), 2, "accuracy")
    bal = RG.read(str(tmp_path / "de"), str(tmp_path / "cov"), 2, "balanced")
    assert round(win["de"]["gap"]["mean"], 6) == -60.0
    assert round(bal["de"]["gap"]["mean"], 6) == 0.0
