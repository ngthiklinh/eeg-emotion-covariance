import pytest

from seedvii import config as C
from seedvii.datasets import DATASETS, EMOEEGMC, FACED, SEEDVII, get_spec


def test_seedvii_spec_is_the_config_tables():
    assert SEEDVII.clip_label == C.CLIP_LABEL
    assert SEEDVII.n_classes == C.N_CLASSES
    assert SEEDVII.all_clips == C.ALL_CLIPS
    assert SEEDVII.clips_by_class == C.CLIPS_BY_EMOTION
    assert SEEDVII.n_rounds == C.N_LOCO_ROUNDS == 12
    assert SEEDVII.has_eye and SEEDVII.n_subjects == 20
    assert all(SEEDVII.session_of(c) == C.CLIP_SESSION[c] for c in C.ALL_CLIPS)


def test_faced_spec():
    assert FACED.n_classes == 9 and FACED.n_subjects == 123 and not FACED.has_eye
    assert FACED.all_clips == list(range(1, 29))
    sizes = sorted(len(v) for v in FACED.clips_by_class.values())
    assert sizes == [3] * 8 + [4]
    assert FACED.class_names[FACED.clip_label[13]] == "neutral"
    assert FACED.class_names[FACED.clip_label[1]] == "anger"
    assert FACED.class_names[FACED.clip_label[28]] == "tenderness"
    assert FACED.n_rounds == 3
    assert FACED.session_of(5) == 0
    assert abs(FACED.chance - 1 / 9) < 1e-12


def test_emoeegmc_spec():
    assert EMOEEGMC.n_classes == 7 and EMOEEGMC.n_subjects == 60 and not EMOEEGMC.has_eye
    assert EMOEEGMC.all_clips == list(range(1, 22))
    assert all(len(v) == 3 for v in EMOEEGMC.clips_by_class.values())
    assert EMOEEGMC.n_rounds == 3
    # README "Guide for labels": sad-dis-fear-neu-joy-ten-ins, three each.
    order = [EMOEEGMC.class_names[EMOEEGMC.clip_label[c]] for c in (1, 4, 7, 10, 13, 16, 19)]
    assert order == ["sadness", "disgust", "fear", "neutral", "joy", "tenderness", "inspiration"]
    assert EMOEEGMC.class_names == ("joy", "inspiration", "tenderness", "fear",
                                    "disgust", "sadness", "neutral")


def test_registry():
    assert DATASETS == ("seedvii", "faced", "emoeegmc")
    assert get_spec("faced") is FACED
    with pytest.raises(ValueError, match="unknown dataset"):
        get_spec("seed")
