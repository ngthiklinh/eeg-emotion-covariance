"""HCNN (Li, Zhang and He, Cognitive Computation 2018) as instantiated here.

The paper is unusually explicit -- a 20 x 20 sparse map, four layers with named
kernel sizes, and a 144-dimensional vector at the flatten -- so these tests pin
the arithmetic that has to come out exactly right, and pin the two places where
the harness deliberately departs from the paper so that a later reader finds
the departure asserted rather than assumed.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from seedvii.models import build_model  # noqa: E402
from seedvii.montage import (SEED_GRID, grid_positions, load_locs,  # noqa: E402
                             sparse_grid_positions)

LABELS = [x for row in SEED_GRID for x in row if x]


@pytest.fixture
def locs_path(tmp_path):
    rows = [f"{i + 1}\t{-170.0 + 5 * i}\t{0.1 + 0.006 * i}\t{lab}"
            for i, lab in enumerate(LABELS)]
    p = tmp_path / "channel_62_pos.locs"
    p.write_text("\n".join(rows) + "\n")
    return str(p)


def test_the_grid_holds_all_62_electrodes_once():
    placed = [x for row in SEED_GRID for x in row if x]
    assert len(placed) == 62
    assert len(set(placed)) == 62


def test_the_sparse_map_is_the_papers_20_by_20(locs_path):
    cells, h, w = sparse_grid_positions(load_locs(locs_path))
    assert (h, w) == (20, 20)
    assert len(cells) == 62
    assert min(r for r, _ in cells) >= 1 and max(r for r, _ in cells) <= 18


def test_every_electrode_is_isolated_by_a_zero_cell(locs_path):
    """The whole point of the sparse map: no two electrodes are adjacent, so a
    2x2 pool cannot merge two of them."""
    cells, _, _ = sparse_grid_positions(load_locs(locs_path))
    taken = set(cells)
    for r, c in cells:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            assert (r + dr, c + dc) not in taken


def test_a_montage_the_grid_does_not_place_is_refused(tmp_path):
    p = tmp_path / "odd.locs"
    p.write_text("1\t-18.0\t0.51\tFP1\n2\t18.0\t0.51\tNOSUCH\n")
    with pytest.raises(ValueError, match="not the placement"):
        grid_positions(load_locs(str(p)))


def test_the_flatten_is_the_papers_144(locs_path):
    m = build_model("hcnn", {"embed_dim": 64}, 19, eeg_dim=310,
                    arch={"montage_path": locs_path})
    assert m.head.in_features == 144


def test_the_map_carries_each_channels_value_to_its_own_cell(locs_path):
    m = build_model("hcnn", {"embed_dim": 64}, 19, eeg_dim=310,
                    arch={"montage_path": locs_path})
    x = torch.arange(310, dtype=torch.float32).reshape(1, 310)
    maps = m.maps(x)
    assert maps.shape == (1, 5, 20, 20)
    cells, _, _ = sparse_grid_positions(load_locs(locs_path))
    for band in range(5):
        for ch, (r, c) in enumerate(cells):
            assert maps[0, band, r, c] == x[0, band * 62 + ch]
    # Everything else stays zero: the paper declines interpolation, "to
    # preserve sparsity and reduce unrelated noise". arange puts a genuine
    # zero at index 0, so 309 of the 310 values are non-zero.
    assert int((maps != 0).sum()) == 309


def test_a_per_band_network_takes_one_input_channel(locs_path):
    m = build_model("hcnn", {"embed_dim": 64}, 19, eeg_dim=310,
                    arch={"montage_path": locs_path, "hcnn_band": 4})
    x = torch.randn(3, 310)
    assert m.maps(x).shape == (3, 1, 20, 20)
    assert m.c1.in_channels == 1
    # band 4 is the fourth block of 62
    assert torch.allclose(m.maps(x).sum((1, 2, 3)), x[:, 3 * 62:4 * 62].sum(1),
                          atol=1e-4)


def test_all_bands_enter_as_five_input_channels(locs_path):
    m = build_model("hcnn", {"embed_dim": 64}, 19, eeg_dim=310,
                    arch={"montage_path": locs_path})
    assert m.c1.in_channels == 5


def test_a_covariance_width_is_refused_rather_than_drawn(locs_path):
    with pytest.raises(ValueError, match="no electrode axis"):
        build_model("hcnn", {"embed_dim": 64}, 19, eeg_dim=9765,
                    arch={"montage_path": locs_path})


def test_hcnn_band_is_refused_for_other_methods():
    with pytest.raises(ValueError, match="not HCNN"):
        build_model("maet", {"embed_dim": 32}, 19, eeg_dim=310,
                    arch={"hcnn_band": 2})


def test_the_adversarial_variant_returns_domain_logits(locs_path):
    m = build_model("hcnn_at", {"embed_dim": 64}, 19, adversarial=True,
                    eeg_dim=310, arch={"montage_path": locs_path})
    logits, dom = m(eeg=torch.randn(4, 310), eye=None, alpha=0.5)
    assert logits.shape == (4, 7) and dom.shape == (4, 19)


def test_hcnn_is_recorded_unverified():
    from seedvii.models import is_verified
    assert is_verified("hcnn") is False
