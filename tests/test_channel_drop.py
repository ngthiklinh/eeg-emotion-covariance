"""Dropping the electrodes an artifact objection names.

Delta is strongest frontally and gamma over temporal sites in this project's own
band-resolved maps, which is exactly where blinks and jaw muscle sit. Both
artifact families are locked to the FILM rather than to the viewer, so on a
shared stimulus set they are a live alternative explanation for a cross-subject
gain. The band ablation excluded "one artifact-prone band carries it"; only a
channel-level drop can exclude "artifact-prone channels carry it".

These tests pin the drop itself: the right electrodes leave, the feature width
follows, and a feature set computed from different electrodes cannot end up
sharing a name with one that was not.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from seedvii.montage import (CHANNEL_GROUPS, SEED_GRID, channel_indices,  # noqa: E402
                             keep_channels, load_locs)

LABELS = [x for row in SEED_GRID for x in row if x]


@pytest.fixture
def locs(tmp_path):
    rows = [f"{i + 1}\t{-170.0 + 5 * i}\t{0.1 + 0.006 * i}\t{lab}"
            for i, lab in enumerate(LABELS)]
    p = tmp_path / "channel_62_pos.locs"
    p.write_text("\n".join(rows) + "\n")
    return load_locs(str(p))


def test_the_groups_name_electrodes_this_montage_has(locs):
    for name, group in CHANNEL_GROUPS.items():
        idx = channel_indices(locs, group)
        assert len(idx) == len(group), name


def test_dropping_frontal_leaves_the_rest_in_order(locs):
    keep = keep_channels(locs, ["frontal"])
    assert len(keep) == 62 - len(CHANNEL_GROUPS["frontal"])
    assert keep == sorted(keep)
    gone = set(channel_indices(locs, CHANNEL_GROUPS["frontal"]))
    assert not (set(keep) & gone)


def test_dropping_both_groups_removes_both(locs):
    keep = keep_channels(locs, ["frontal", "temporal"])
    assert len(keep) == 62 - 14 - 6


def test_an_unknown_group_is_refused(locs):
    with pytest.raises(ValueError, match="unknown channel group"):
        keep_channels(locs, ["occipital"])


def test_a_montage_missing_an_electrode_is_refused(tmp_path):
    p = tmp_path / "short.locs"
    p.write_text("1\t-18.0\t0.51\tFP1\n")
    with pytest.raises(ValueError, match="montage lacks"):
        keep_channels(load_locs(str(p)), ["frontal"])


def _extractor(which):
    """scripts/extract.py, with ``channel_keep`` bound to one extractor's."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts", "extract.py")
    spec = importlib.util.spec_from_file_location("extract", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.channel_keep = getattr(mod, f"{which}_channel_keep")
    return mod


@pytest.mark.parametrize("script", ["cov", "de"])
def test_a_drop_changes_the_feature_name(script, tmp_path):
    """Two feature sets computed from different electrodes must not share a
    name: a later read would pair rows that are not comparable."""
    rows = [f"{i + 1}\t{-170.0 + 5 * i}\t{0.1 + 0.006 * i}\t{lab}"
            for i, lab in enumerate(LABELS)]
    p = tmp_path / "channel_62_pos.locs"
    p.write_text("\n".join(rows) + "\n")
    mod = _extractor(script)
    keep, tag = mod.channel_keep("frontal", str(p))
    assert tag and len(keep) == 48
    none_keep, none_tag = mod.channel_keep("", "")
    assert none_keep is None and none_tag == ""


@pytest.mark.parametrize("script", ["cov", "de"])
def test_a_drop_without_a_montage_is_refused(script):
    mod = _extractor(script)
    with pytest.raises(SystemExit, match="--montage"):
        mod.channel_keep("frontal", "")


def test_the_covariance_width_follows_the_channel_count():
    """48 channels give 48*49/2 = 1176 numbers per band, not 1953. The width
    changing is the point: it can only remove information, so a gain that
    survives is not carried by what was removed."""
    mod = _extractor("cov")
    sig = np.random.default_rng(0).standard_normal((48, 800 * 2))
    f = mod.cov_features(sig, 2)
    assert f.shape == (2, 5, 48 * 49 // 2)
