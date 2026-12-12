"""RGNN (Zhong et al., TAFFC 2022) as instantiated here.

The model is a comparison baseline, so what matters is that it is the paper's
model where the paper is explicit and visibly not where it is silent. These
tests pin the explicit parts -- a symmetric adjacency initialised from scalp
geometry with nine negative left-right pairs, degree normalisation from |A|,
sum pooling, the L1 penalty reaching the loss -- and pin the refusals that stop
it being run on a feature it cannot represent.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from seedvii.models import RGNN, build_model  # noqa: E402
from seedvii.montage import (RGNN_GLOBAL_PAIRS, global_pairs, load_locs,  # noqa: E402
                             rgnn_adjacency, sparsity)

#: Every label RGNN's nine global pairs name, plus two that none of them do.
LABELS = ["FP1", "FP2", "AF3", "AF4", "F5", "F6", "FC5", "FC6", "C5", "C6",
          "CP5", "CP6", "P5", "P6", "PO5", "PO6", "O1", "O2", "CZ", "PZ"]


@pytest.fixture
def locs_path(tmp_path):
    rows = [f"{i + 1}\t{-170.0 + 17 * i}\t{0.15 + 0.035 * i}\t{lab}"
            for i, lab in enumerate(LABELS)]
    p = tmp_path / "channel_62_pos.locs"
    p.write_text("\n".join(rows) + "\n")
    return str(p)


def test_the_nine_global_pairs_are_found_by_label(locs_path):
    pairs = global_pairs(load_locs(locs_path))
    assert len(pairs) == len(RGNN_GLOBAL_PAIRS) == 9
    assert (0, 1) in pairs                      # FP1, FP2 lead the file


def test_a_montage_missing_a_named_electrode_is_refused(tmp_path):
    p = tmp_path / "short.locs"
    p.write_text("1\t-18.0\t0.51\tFP1\n2\t18.0\t0.51\tFP2\n")
    with pytest.raises(ValueError, match="AF3"):
        global_pairs(load_locs(str(p)))


def test_the_global_pairs_are_the_local_value_minus_one(locs_path):
    locs = load_locs(locs_path)
    a = rgnn_adjacency(locs, delta=0.06)
    from seedvii.montage import adjacency, positions
    local = adjacency(positions(locs), 0.06)
    for i, j in global_pairs(locs):
        assert a[i, j] == pytest.approx(local[i, j] - 1.0)
        assert a[i, j] == pytest.approx(a[j, i])
    assert np.allclose(a, a.T)


def test_density_falls_as_delta_falls(locs_path):
    """delta is the calibration knob RGNN sets from a density criterion, so it
    has to move density monotonically for the calibration to mean anything."""
    locs = load_locs(locs_path)
    from seedvii.montage import adjacency, positions
    pos = positions(locs)
    ds = [sparsity(adjacency(pos, d)) for d in (0.005, 0.02, 0.06, 0.2)]
    assert ds == sorted(ds)


def test_the_adjacency_stays_symmetric_after_a_gradient_step(locs_path):
    m = build_model("rgnn", {"embed_dim": 16}, 19, eeg_dim=len(LABELS) * 5,
                    arch={"montage_path": locs_path})
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    logits, _ = m(eeg=torch.randn(8, len(LABELS) * 5), eye=None)
    (logits.sum() + m.regularization()).backward()
    opt.step()
    a = m.adjacency()
    assert torch.allclose(a, a.T, atol=1e-6)


def test_the_l1_penalty_scales_with_alpha(locs_path):
    kw = dict(eeg_dim=len(LABELS) * 5)
    a = build_model("rgnn", {"embed_dim": 16}, 19,
                    arch={"montage_path": locs_path, "rgnn_l1": 0.0}, **kw)
    b = build_model("rgnn", {"embed_dim": 16}, 19,
                    arch={"montage_path": locs_path, "rgnn_l1": 2e-3}, **kw)
    assert float(a.regularization()) == 0.0
    assert float(b.regularization()) > 0.0
    assert float(b.regularization()) == pytest.approx(
        2e-3 * float(b.adjacency().abs().sum()), rel=1e-6)


def test_degree_normalisation_uses_absolute_values(locs_path):
    """The global entries are negative by construction, so a degree matrix built
    from A rather than |A| can divide by something near zero."""
    m = build_model("rgnn", {"embed_dim": 16}, 19, eeg_dim=len(LABELS) * 5,
                    arch={"montage_path": locs_path})
    s = m._normalised()
    assert torch.isfinite(s).all()
    d = m.adjacency().abs().sum(-1)
    assert (d > 0).all()


def test_pooling_is_over_nodes_and_sums(locs_path):
    """Sum pooling, not mean: the paper cites its greater expressive power, and
    the two differ by a factor of n that a later LayerNorm would hide."""
    m = build_model("rgnn", {"embed_dim": 8}, 19, eeg_dim=len(LABELS) * 5,
                    arch={"montage_path": locs_path}).eval()
    x = torch.randn(3, len(LABELS) * 5)
    with torch.no_grad():
        b = x.size(0)
        h = m.W(x.reshape(b, m.n_band, m.n_chan).transpose(1, 2))
        for _ in range(m.n_layers):
            h = m._normalised() @ h
        expected = m.head(torch.relu(h).sum(1))
        assert torch.allclose(m(eeg=x, eye=None)[0], expected, atol=1e-5)


def test_a_covariance_width_is_refused_rather_than_reshaped(locs_path):
    with pytest.raises(ValueError, match="no electrode axis"):
        build_model("rgnn", {"embed_dim": 16}, 19, eeg_dim=9765,
                    arch={"montage_path": locs_path})


def test_a_missing_montage_path_is_refused(locs_path):
    with pytest.raises(ValueError, match="montage_path"):
        build_model("rgnn", {"embed_dim": 16}, 19, eeg_dim=len(LABELS) * 5)


def test_rgnn_flags_are_refused_for_other_methods(locs_path):
    with pytest.raises(ValueError, match="not RGNN"):
        build_model("maet", {"embed_dim": 16}, 19, eeg_dim=310,
                    arch={"rgnn_l1": 1e-3})


def test_the_adversarial_variant_returns_domain_logits(locs_path):
    m = build_model("rgnn_at", {"embed_dim": 16}, 19, adversarial=True,
                    eeg_dim=len(LABELS) * 5, arch={"montage_path": locs_path})
    logits, dom = m(eeg=torch.randn(4, len(LABELS) * 5), eye=None, alpha=0.5)
    assert logits.shape == (4, 7)
    assert dom.shape == (4, 19)


def test_rgnn_is_recorded_unverified():
    from seedvii.models import is_verified
    assert is_verified("rgnn") is False
    assert is_verified("rgnn_at") is False
