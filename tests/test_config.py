"""The clip->emotion table is the foundation of every split; check it against
the paper's Fig. 1 rather than trusting the transcription."""

import numpy as np

from seedvii.config import (ALL_CLIPS, CLIPS_BY_EMOTION, CLIP_LABEL, CLIP_SESSION,
                            EMOTION_MAP, N_CLASSES, hp_grid, hp_key)


def test_eighty_distinct_clips():
    assert len(ALL_CLIPS) == 80
    assert ALL_CLIPS == list(range(1, 81))


def test_per_emotion_counts_match_the_paper():
    # Section III-A: 12 clips for each basic emotion, 8 for neutral.
    for name, cls in EMOTION_MAP.items():
        expected = 8 if name == "neutral" else 12
        assert len(CLIPS_BY_EMOTION[cls]) == expected, name
    assert sum(len(v) for v in CLIPS_BY_EMOTION.values()) == 80


def test_five_emotions_per_session():
    # "For each session, only five out of seven emotions were elicited"
    for s in range(4):
        clips = [c for c in ALL_CLIPS if CLIP_SESSION[c] == s]
        assert len(clips) == 20
        assert len({CLIP_LABEL[c] for c in clips}) == 5


def test_each_session_is_class_balanced():
    # Fig. 1: the ABCDE-EDCBA-ABCDE-EDCBA layout gives 4 clips per emotion present.
    for s in range(4):
        clips = [c for c in ALL_CLIPS if CLIP_SESSION[c] == s]
        _, counts = np.unique([CLIP_LABEL[c] for c in clips], return_counts=True)
        assert set(counts.tolist()) == {4}


def test_neutral_only_in_sessions_1_and_2():
    sessions = {CLIP_SESSION[c] for c in CLIPS_BY_EMOTION[EMOTION_MAP["neutral"]]}
    assert sessions == {0, 1}


def test_hp_grid_is_eighteen_and_unique():
    grid = hp_grid()
    assert len(grid) == 18
    assert len({hp_key(h) for h in grid}) == 18
