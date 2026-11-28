"""Amendment A2: frontal / temporal groups by one naming rule for every montage."""
import os
import sys

import pytest

import seedvii
from seedvii.montage import CHANNEL_GROUPS, channel_names, group_by_rule

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import extract_cov as EC  # noqa: E402

TABLES = os.path.join(os.path.dirname(seedvii.__file__), "clip_tables")
SEEDVII = ("FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 "
           "FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 "
           "P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2").split()


def test_rule_reproduces_the_seedvii_groups():
    for g in ("frontal", "temporal"):
        assert group_by_rule(SEEDVII, g) == list(CHANNEL_GROUPS[g])


def test_rule_on_emoeegmc_and_faced():
    emo = channel_names(os.path.join(TABLES, "emoeegmc_channels.txt"))
    assert len(group_by_rule(emo, "frontal")) == 18
    assert {"AF7", "AF8", "F9", "F10"} <= set(group_by_rule(emo, "frontal"))
    assert group_by_rule(emo, "temporal") == ["FT7", "FT8", "T7", "T8", "TP7", "TP8",
                                              "TP9", "TP10"]
    faced = channel_names(os.path.join(TABLES, "faced_channels.txt"))
    assert len(faced) == 30
    assert group_by_rule(faced, "frontal") == ["Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8"]
    assert group_by_rule(faced, "temporal") == ["T7", "T8"]


def test_unknown_group_refused():
    with pytest.raises(ValueError):
        group_by_rule(SEEDVII, "occipital")


def test_drop_with_a_text_montage(tmp_path):
    keep, tag = EC.channel_keep("frontal,temporal",
                                os.path.join(TABLES, "faced_channels.txt"))
    assert tag == "noft" and len(keep) == 21
