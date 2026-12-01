"""read_clip_gain: per-clip accuracy is recovered from the confusion rows."""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    path = os.path.join(HERE, "..", "scripts", "read_clip_gain.py")
    spec = importlib.util.spec_from_file_location("read_clip_gain", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LABEL = {10: 0, 11: 1, 12: 0, 13: 1}


def _row(subject, clips, conf, cell="S4", rnd=0, seed=0):
    return {"cell": cell, "round": rnd, "seed": seed, "test_subject": subject,
            "test_clips": clips, "confusion": json.dumps(conf),
            "accuracy": float(np.trace(np.array(conf)) / np.sum(conf))}


def test_one_clip_per_class_is_read_from_its_confusion_row():
    m = _load()
    rows = [_row(1, [10, 11], [[3, 1], [0, 4]])]
    acc, skipped = m.clip_table(rows, "S4", [0], LABEL)
    assert skipped == 0
    assert acc[(1, 10)] == 0.75 and acc[(1, 11)] == 1.0


def test_round_with_two_clips_of_one_class_is_skipped():
    m = _load()
    rows = [_row(1, [10, 12], [[3, 1], [0, 0]])]
    acc, skipped = m.clip_table(rows, "S4", [0], LABEL)
    assert skipped == 1 and acc == {}


def test_seeds_are_averaged_and_other_cells_ignored():
    m = _load()
    rows = [_row(2, [10, 11], [[1, 1], [0, 2]], seed=0),
            _row(2, [10, 11], [[2, 0], [0, 2]], seed=1),
            _row(2, [10, 11], [[0, 2], [0, 2]], cell="S3p")]
    acc, _ = m.clip_table(rows, "S4", [0], LABEL)
    assert acc[(2, 10)] == 0.75


def test_two_way_interval_brackets_a_constant_matrix():
    m = _load()
    D = np.full((5, 4), 2.0)
    lo, hi = m.two_way_ci(D)
    assert lo == hi == 2.0
