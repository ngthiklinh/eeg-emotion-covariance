"""PREREG A9, Part 3: window selection by position within each clip."""
from types import SimpleNamespace

import numpy as np
import torch

from seedvii.config import WINDOW_SELECTS
from seedvii.runner import Job
from seedvii.train import apply_window_select, window_positions, window_rule_mask

# subject 1: clip 5 has 12 windows, clip 6 has 4; subject 2: clip 5 has 10.
SUBJ = np.array([1] * 16 + [2] * 10)
CLIP = np.array([5] * 12 + [6] * 4 + [5] * 10)


def _gpu():
    pos, cnt = window_positions(SUBJ, CLIP)
    return SimpleNamespace(win_pos=torch.from_numpy(pos), win_n=torch.from_numpy(cnt))


def test_positions_restart_per_subject_and_clip():
    pos, cnt = window_positions(SUBJ, CLIP)
    assert pos.tolist() == list(range(12)) + list(range(4)) + list(range(10))
    assert cnt.tolist() == [12] * 12 + [4] * 4 + [10] * 10


def test_last7_keeps_the_end_and_short_clips_whole():
    g = _gpu()
    m = window_rule_mask(g.win_pos, g.win_n, "last7")
    idx = torch.nonzero(m).flatten().tolist()
    assert idx == list(range(5, 12)) + list(range(12, 16)) + list(range(19, 26))


def test_spread7_has_seven_per_long_clip_spread_over_it():
    g = _gpu()
    m = window_rule_mask(g.win_pos, g.win_n, "spread7")
    first = torch.nonzero(m[:12]).flatten().tolist()
    assert len(first) == 7 and first[0] == 0 and first[-1] == 11
    assert int(m[12:16].sum()) == 4          # short clip kept whole
    assert int(m[16:].sum()) == 7


def test_scored_windows_identical_across_rows_and_train_counts_match():
    g = _gpu()
    idx = torch.arange(len(SUBJ))
    tests, trains = {}, {}
    for sel in ("all:last7", "last7:last7", "spread7:last7"):
        tr, va, te = apply_window_select(g, SimpleNamespace(window_select=sel), idx, idx, idx)
        tests[sel], trains[sel] = te.tolist(), tr.tolist()
        assert tr.tolist() == va.tolist()     # validation follows training
    assert tests["all:last7"] == tests["last7:last7"] == tests["spread7:last7"]
    assert len(trains["last7:last7"]) == len(trains["spread7:last7"])
    assert len(trains["all:last7"]) == len(SUBJ)


def test_default_is_a_no_op_and_ids_stand():
    g = _gpu()
    idx = torch.arange(len(SUBJ))
    tr, va, te = apply_window_select(g, SimpleNamespace(window_select="all:all"), idx, idx, idx)
    assert tr is idx and te is idx
    j = Job("S3", 0, 0, "maet", 9, "per_session", "eeg")
    assert "|ws" not in j.id("S3_s01_-")
    j2 = Job("S3", 0, 0, "maet", 9, "per_session", "eeg", window_select="spread7:last7")
    assert j2.id("S3_s01_-").endswith("|wsspread7-last7")
    assert "spread7:last7" in WINDOW_SELECTS
