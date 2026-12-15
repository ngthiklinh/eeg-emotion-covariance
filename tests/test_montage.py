"""Electrode geometry.

Nothing in this harness knew where the electrodes were. Every relational prior
depends on getting this right, and a wrong mapping produces a model trained on
an imaginary scalp whose accuracy still looks plausible -- so the geometry is
checked against facts about the 10-20 system, not against itself.
"""
import math
import os

import numpy as np
import pytest

from seedvii.montage import (Electrode, adjacency, distances, hemisphere_pairs,
                             load_locs, positions)

# The first rows of the dataset's own channel_62_pos.locs, verbatim.
HEAD = """1            -18         0.51111             FP1
2              0         0.51111             FPZ
3             18         0.51111             FP2
4            -23         0.41111             AF3
5             23         0.41111             AF4
6            -54         0.51111             F7
7            -39         0.33333             F3
8              0         0.25555             FZ
9             39         0.33333             F4
10            54         0.51111             F8
"""


@pytest.fixture
def locs_file(tmp_path):
    p = tmp_path / "channel.locs"
    p.write_text(HEAD)
    return str(p)


def test_parses_the_datasets_own_format(locs_file):
    locs = load_locs(locs_file)
    assert len(locs) == 10
    assert locs[0] == Electrode(1, -18.0, 0.51111, "FP1")
    assert locs[7].label == "FZ"


def test_a_gap_in_the_indices_is_refused(tmp_path):
    p = tmp_path / "bad.locs"
    p.write_text("1 -18 0.5 FP1\n3 18 0.5 FP2\n")
    with pytest.raises(ValueError, match="not 1..2 in order|1\\.\\.2"):
        load_locs(str(p))


def test_a_malformed_row_names_its_line(tmp_path):
    p = tmp_path / "bad.locs"
    p.write_text("1 -18 0.5 FP1\n2 0 0.5\n")
    with pytest.raises(ValueError, match=r"bad\.locs:2"):
        load_locs(str(p))


def test_positions_lie_on_the_unit_sphere(locs_file):
    pos = positions(load_locs(locs_file))
    assert np.allclose(np.linalg.norm(pos, axis=1), 1.0)


def test_left_and_right_partners_are_mirrored(locs_file):
    """FP1 and FP2 are at -18 and +18 degrees at equal radius. If the azimuth
    convention were wrong they would not come out as mirror images."""
    pos = positions(load_locs(locs_file))
    fp1, fp2 = pos[0], pos[2]
    assert fp1[0] == pytest.approx(fp2[0])       # same front-back
    assert fp1[1] == pytest.approx(-fp2[1])      # opposite left-right
    assert fp1[2] == pytest.approx(fp2[2])       # same height


def test_a_midline_electrode_sits_on_the_midline(locs_file):
    pos = positions(load_locs(locs_file))
    assert pos[1][1] == pytest.approx(0.0, abs=1e-12)   # FPZ
    assert pos[7][1] == pytest.approx(0.0, abs=1e-12)   # FZ


def test_radius_half_reaches_the_equator():
    """The format's own claim: radius 0.5 is the equator, so z must be 0."""
    pos = positions([Electrode(1, 0.0, 0.5, "T")])
    assert pos[0][2] == pytest.approx(0.0, abs=1e-12)


def test_a_smaller_radius_is_nearer_the_vertex(locs_file):
    """FZ (0.25555) must sit higher than FP1 (0.51111)."""
    pos = positions(load_locs(locs_file))
    assert pos[7][2] > pos[0][2]


def test_distances_are_symmetric_with_a_zero_diagonal(locs_file):
    d = distances(positions(load_locs(locs_file)))
    assert np.allclose(d, d.T)
    assert np.allclose(np.diag(d), 0.0)


def test_neighbours_are_closer_than_distant_electrodes(locs_file):
    """FP1-FPZ must be closer than FP1-F8, or the geometry is not geometry."""
    d = distances(positions(load_locs(locs_file)))
    assert d[0, 1] < d[0, 9]


def test_adjacency_is_bounded_symmetric_and_decreasing(locs_file):
    a = adjacency(positions(load_locs(locs_file)))
    assert np.allclose(a, a.T)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert np.allclose(np.diag(a), 1.0)
    d = distances(positions(load_locs(locs_file)))
    assert a[0, 1] > a[0, 9], "a nearer pair must not get a weaker edge"


def test_delta_is_the_only_calibration_knob(locs_file):
    pos = positions(load_locs(locs_file))
    assert (adjacency(pos, delta=0.5) >= adjacency(pos, delta=0.05)).all()


def test_hemisphere_pairs_use_the_odd_left_even_right_convention(locs_file):
    pairs, mid = hemisphere_pairs(load_locs(locs_file))
    labels = [e.label for e in load_locs(locs_file)]
    got = {(labels[i], labels[j]) for i, j in pairs}
    assert ("FP1", "FP2") in got
    assert ("AF3", "AF4") in got
    assert ("F7", "F8") in got
    assert {labels[i] for i in mid} == {"FPZ", "FZ"}


def test_an_unpaired_electrode_is_simply_absent(tmp_path):
    p = tmp_path / "odd.locs"
    p.write_text("1 -18 0.5 FP1\n2 0 0.5 FPZ\n")     # FP2 missing
    pairs, mid = hemisphere_pairs(load_locs(str(p)))
    assert pairs == []
    assert mid == [1]


def test_the_real_montage_if_it_is_present():
    """Runs only where the dataset is mounted. 62 electrodes, unique labels,
    and every off-midline electrode paired -- the three facts a wrong file
    would break."""
    for cand in ("DatasetSEED-VII/channel_62_pos.locs",
                 os.path.expanduser("~/eeg/DatasetSEED-VII/channel_62_pos.locs")):
        if os.path.exists(cand):
            locs = load_locs(cand)
            assert len(locs) == 62
            assert len({e.label for e in locs}) == 62
            pairs, mid = hemisphere_pairs(locs)
            assert 2 * len(pairs) + len(mid) == 62, (
                f"{62 - 2 * len(pairs) - len(mid)} electrodes are neither "
                f"paired nor midline")
            return
    pytest.skip("dataset not mounted")


# ------------------------------------------------------- attention bias

def test_attention_bias_leaves_the_class_token_unbiased(locs_file):
    """The class token has no scalp position. Giving it a geometric affinity
    to any electrode would invent one, so its row and column stay zero."""
    from seedvii.montage import attention_bias
    B = attention_bias(load_locs(locs_file))
    assert B.shape == (11, 11)
    assert (B[0, :] == 0).all() and (B[:, 0] == 0).all()
    assert B[1:, 1:].max() > 0


def test_attention_bias_matches_the_adjacency_it_wraps(locs_file):
    from seedvii.montage import attention_bias
    locs = load_locs(locs_file)
    B = attention_bias(locs, delta=0.1)
    assert np.allclose(B[1:, 1:], adjacency(positions(locs), delta=0.1))


def test_attention_bias_is_symmetric(locs_file):
    from seedvii.montage import attention_bias
    B = attention_bias(load_locs(locs_file))
    assert np.allclose(B, B.T)
