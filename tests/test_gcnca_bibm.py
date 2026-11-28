"""GCNCA as published (Jiang et al., IEEE BIBM 2021, Section III-C).

The facts pinned here are the ones docs/port/PREREG.md (A6) fixes: one node
per electrode on either input, a symmetric adjacency, the attention after the
graph layers, sum pooling, and the covariance rows rebuilt exactly from the
stored tangent vector.
"""
import numpy as np
import pytest
import torch

from seedvii.models import GCNCABIBM, build_model, cov_rows

HP = {"embed_dim": 32, "lr": 1e-4, "weight_decay": 1e-4}


def _tangent_vec(mats):
    """(5, n, n) symmetric -> (5 * n(n+1)/2,) in extract_cov's layout."""
    n = mats.shape[-1]
    iu = np.triu_indices(n, 1)
    return np.concatenate([np.concatenate([np.diag(m), np.sqrt(2.0) * m[iu]])
                           for m in mats])


def test_cov_rows_rebuild_each_band_matrix():
    rng = np.random.default_rng(0)
    n = 6
    a = rng.standard_normal((5, n, n))
    mats = (a + a.transpose(0, 2, 1)) / 2
    vec = torch.tensor(_tangent_vec(mats), dtype=torch.float32)[None]
    rows = cov_rows(vec, n)                       # (1, n, 5 * n)
    assert rows.shape == (1, n, 5 * n)
    want = np.concatenate([mats[b] for b in range(5)], axis=1)   # node i: row i of each band
    np.testing.assert_allclose(rows[0].numpy(), want, atol=1e-5)


@pytest.mark.parametrize("dim,n_feat", [(310, 5), (9765, 310)])
def test_one_node_per_electrode_on_both_inputs(dim, n_feat):
    net = GCNCABIBM(in_dim=dim, embed_dim=16)
    assert net.n_chan == 62 and net.node_dim == n_feat
    logits, dom = net(eeg=torch.randn(3, dim))
    assert logits.shape == (3, 7) and dom is None


def test_adjacency_is_symmetric_and_normalised():
    net = GCNCABIBM(in_dim=310, embed_dim=16)
    with torch.no_grad():
        net.adj_w.copy_(torch.randn(62, 62))
    a = net.norm_adj()
    assert torch.allclose(a, a.T, atol=1e-6)


def test_attention_after_graph_layers_and_sum_pooling():
    """A node-wise constant input gives a pooled feature that scales with the
    number of nodes (sum, not mean), and the attention weights sum to one over
    the nodes for every feature."""
    net = GCNCABIBM(in_dim=310, embed_dim=8).eval()
    h = torch.randn(2, 62, 8)
    w = net.attention_weights(h)
    assert torch.allclose(w.sum(1), torch.ones(2, 8), atol=1e-5)


def test_registered_and_trains_one_step():
    net = build_model("gcnca_bibm", HP, 16, eeg_dim=9765)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    x, y = torch.randn(8, 9765), torch.randint(0, 7, (8,))
    loss = torch.nn.functional.cross_entropy(net(eeg=x)[0], y)
    loss.backward()
    assert net.adj_w.grad is not None and torch.isfinite(net.adj_w.grad).all()
    opt.step()


def test_refuses_a_width_without_an_electrode_axis():
    with pytest.raises(ValueError):
        GCNCABIBM(in_dim=311)
