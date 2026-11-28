"""The architecture arms, the per_session normaliser and test-time BN adaptation.

Each arm defaults to the published behaviour, so the guiding property throughout
is: **with every flag at its default, nothing changes**.  A new arm that silently
altered the baseline would invalidate every row already on disk.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from seedvii.config import EEG_DIM, EYE_DIM, N_CLASSES
from seedvii.models import (ARCH_DEFAULTS, MAET, MultiViewEmbedding,
                            PaperMultiViewEmbedding, build_model, count_params)
from seedvii.runner import Job
from seedvii.train import GpuData, TrainConfig, adapt_bn


# --------------------------------------------------------------------------- #
#  A1 / R3 -- readout
# --------------------------------------------------------------------------- #

def _maet(**kw):
    torch.manual_seed(0)
    return MAET(embed_dim=16, **kw).eval()


def test_default_arch_preserves_the_released_repository():
    """The default must preserve historical repo-exact rows.

    Asserted as two claims rather than one dict equality, because a new arch
    family for a different model legitimately adds keys: the fusion family must
    still carry the released repository's values, and every key outside it must
    be INERT by default -- otherwise adding a family would silently change what
    a default MAET run measures.
    """
    from seedvii.models import (EYE_COND_KEYS, FUSION_ARCH_KEYS,
                                HCNN_ARCH_KEYS, RGNN_ARCH_KEYS,
                                SPATIAL_ARCH_KEYS, TOKEN_ARCH_KEYS)

    released = {"fusion_readout": "cls", "domain_readout": "cls",
                "fusion_norm": False, "fusion_mode": "sum",
                "aux_heads": False, "semantics": "repo"}
    assert {k: ARCH_DEFAULTS[k] for k in FUSION_ARCH_KEYS} == released
    assert set(FUSION_ARCH_KEYS) == set(released)
    # No prior, no montage read, and the token axis the encoder already used.
    assert {k: ARCH_DEFAULTS[k] for k in SPATIAL_ARCH_KEYS} == {
        "spatial_prior": None, "spatial_delta": 0.06, "montage_path": None}
    assert {k: ARCH_DEFAULTS[k] for k in TOKEN_ARCH_KEYS} == {
        "token_axis": "channel"}
    # The eye-conditioning family is inert by default too.
    assert {k: ARCH_DEFAULTS[k] for k in EYE_COND_KEYS} == {"eye_mode": "none"}
    # Every key belongs to exactly one family, so build_model's guards between
    # them cover the whole dict.
    fams = (set(FUSION_ARCH_KEYS), set(SPATIAL_ARCH_KEYS), set(EYE_COND_KEYS),
            set(RGNN_ARCH_KEYS), set(HCNN_ARCH_KEYS), set(TOKEN_ARCH_KEYS))
    assert set(ARCH_DEFAULTS) == set().union(*fams)
    assert sum(len(f) for f in fams) == len(set().union(*fams)), "families overlap"


# --------------------------------------------------------------------------- #
#  Paper-vs-repository semantic arm
# --------------------------------------------------------------------------- #

def test_paper_multiview_has_equal_parameter_count_but_different_factorisation():
    repo = MultiViewEmbedding(EEG_DIM, 16, 5)
    paper = PaperMultiViewEmbedding(EEG_DIM, 16, 5)
    assert count_params(repo) == count_params(paper)
    assert len(paper.transforms) == 5
    assert paper.gate.out_features == 16
    assert repo.transform1.out_features == 16
    assert repo.transform2.out_features == 5 * 16


def test_paper_semantics_match_the_equations_that_differ_from_model_py():
    repo = _maet(semantics="repo")
    readme = _maet(semantics="repo_readme")
    paper = _maet(semantics="paper")

    assert isinstance(repo.eeg_transform, MultiViewEmbedding)
    assert isinstance(readme.eeg_transform, MultiViewEmbedding)
    assert isinstance(paper.eeg_transform, PaperMultiViewEmbedding)
    assert next(m for m in repo.modules() if isinstance(m, nn.LayerNorm)).eps == 1e-5
    assert next(m for m in readme.modules() if isinstance(m, nn.LayerNorm)).eps == 1e-6
    assert next(m for m in paper.modules() if isinstance(m, nn.LayerNorm)).eps == 1e-6
    assert repo.blocks[0].attn.scale == pytest.approx((16 // 4) ** -0.5)
    assert paper.blocks[0].attn.scale == pytest.approx(16 ** -0.5)


def test_paper_mixffn_receives_gradient_in_eeg_only_repo_mixffn_does_not():
    eeg = torch.randn(4, EEG_DIM)
    for semantics, should_receive in (("repo", False), ("paper", True)):
        model = MAET(embed_dim=16, semantics=semantics)
        model(eeg=eeg, eye=None)[0].sum().backward()
        grads = [p.grad for p in model.blocks[-1].mlp_vl.parameters()]
        assert any(g is not None and bool(g.abs().sum() > 0) for g in grads) is should_receive


def test_invalid_semantics_is_rejected():
    with pytest.raises(ValueError, match="semantics"):
        MAET(semantics="invented")


def test_pooled_fusion_reads_the_view_tokens_cls_ignores_them():
    """The defect: with 'cls' the multimodal readout depends only on the two cls
    tokens, so perturbing all 10 view tokens leaves the prediction untouched.
    'pooled' must depend on them."""
    eeg = torch.randn(4, EEG_DIM)
    eye = torch.randn(4, EYE_DIM)

    for readout, should_change in (("cls", False), ("pooled", True)):
        m = _maet(fusion_readout=readout)

        # Perturb every view token, leaving both cls tokens exactly as they were.
        def hook(_mod, _inp, out, _m=m):
            out = out.clone()
            out[:, 1:_m.eeg_seq_len + 1] += 5.0        # eeg view tokens
            out[:, _m.eeg_seq_len + 2:] += 5.0         # eye view tokens
            return out

        with torch.no_grad():
            base = m(eeg=eeg, eye=eye)[0]
            handle = m.norm.register_forward_hook(hook)
            perturbed = m(eeg=eeg, eye=eye)[0]
            handle.remove()

        changed = not torch.allclose(base, perturbed, atol=1e-6)
        assert changed is should_change, (
            f"fusion_readout={readout!r}: view tokens "
            f"{'must' if should_change else 'must not'} affect the prediction")


def test_pooled_domain_readout_feeds_the_adversary_what_the_head_reads():
    """EEG-only: the head reads x[:,1:].mean(1) but the published adversary reads
    x[:,0]. 'pooled' must make the adversary see the head's representation."""
    eeg = torch.randn(6, EEG_DIM)

    def probe(readout):
        """Return (what the adversary saw, the post-norm token sequence)."""
        m = _maet(domain_generalization=True, num_domains=3, domain_readout=readout)
        seen = {}
        h1 = m.domain_classifier.register_forward_pre_hook(
            lambda _m, inp, _s=seen: _s.__setitem__("adv", inp[0].detach().clone()))
        h2 = m.norm.register_forward_hook(
            lambda _m, _i, out, _s=seen: _s.__setitem__("x", out.detach().clone()))
        with torch.no_grad():
            m(eeg=eeg, eye=None, alpha=1.0)
        h1.remove()
        h2.remove()
        return seen["adv"], seen["x"]

    adv_cls, x = probe("cls")
    adv_pooled, _ = probe("pooled")

    assert not torch.allclose(x[:, 0], x[:, 1:].mean(1), atol=1e-5), \
        "the two readouts are identical here, so this test proves nothing"
    assert torch.allclose(adv_cls, x[:, 0], atol=1e-5), \
        "cls readout must feed the adversary the cls token"
    assert torch.allclose(adv_pooled, x[:, 1:].mean(1), atol=1e-5), \
        "pooled readout must feed the adversary the head's pooled representation"


def test_aux_heads_only_fire_in_multimodal_mode():
    m = _maet(aux_heads=True)
    eeg, eye = torch.randn(3, EEG_DIM), torch.randn(3, EYE_DIM)
    with torch.no_grad():
        assert m(eeg=eeg, eye=None)[2] is None, "unimodal step needs no aux heads"
        aux = m(eeg=eeg, eye=eye)[2]
    assert aux is not None and len(aux) == 2
    assert all(a.shape == (3, N_CLASSES) for a in aux)


@pytest.mark.parametrize("fusion_readout", ["cls", "pooled"])
def test_aux_heads_read_pooled_whatever_the_fusion_gate_reads(fusion_readout):
    """head_eeg/head_eye are the same layers the unimodal paths use, and those
    read the pooled view tokens. Supervising them on the cls token under
    fusion_readout='cls' would train a head on one representation and apply it
    to another at unimodal inference."""
    eeg, eye = torch.randn(4, EEG_DIM), torch.randn(4, EYE_DIM)
    m = _maet(aux_heads=True, fusion_readout=fusion_readout)

    cap = {}
    h = m.norm.register_forward_hook(
        lambda _m, _i, out, c=cap: c.setdefault("x", out.detach()))
    with torch.no_grad():
        aux = m(eeg=eeg, eye=eye)[2]
    h.remove()

    x = cap["x"]
    assert x.shape[1] == 2 * (m.eeg_seq_len + 1)
    with torch.no_grad():
        pooled_eeg = m.head_eeg(x[:, 1:m.eeg_seq_len + 1].mean(1))
        from_cls = m.head_eeg(x[:, 0])
    assert torch.allclose(aux[0], pooled_eeg, atol=1e-5), \
        f"fusion_readout={fusion_readout}: aux head must read the pooled tokens"
    assert not torch.allclose(aux[0], from_cls, atol=1e-5)


def test_aux_heads_off_by_default_returns_none():
    with torch.no_grad():
        aux = _maet()(eeg=torch.randn(2, EEG_DIM), eye=torch.randn(2, EYE_DIM))[2]
    assert aux is None


def test_fusion_norm_equalises_branch_scale():
    """Without the norm, a branch with large activations dominates the gate
    regardless of how informative it is."""
    from seedvii.models import Fusion
    torch.manual_seed(0)
    big, small = torch.randn(8, 16) * 50.0, torch.randn(8, 16) * 0.01

    plain, normed = Fusion(16, norm=False).eval(), Fusion(16, norm=True).eval()
    normed.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        out_plain, out_normed = plain(big, small), normed(big, small)
    # The un-normalised fusion output inherits the big branch's scale outright.
    assert out_plain.abs().mean() > 10 * out_normed.abs().mean()


# --------------------------------------------------------------------------- #
#  build_model plumbing
# --------------------------------------------------------------------------- #

def test_build_model_rejects_arch_for_models_that_cannot_honour_it():
    hp = {"embed_dim": 16, "lr": 1e-4, "weight_decay": 1e-4}
    for method in ("gcnca", "transformer"):
        with pytest.raises(ValueError, match="arch arms"):
            build_model(method, hp, 3, arch={"fusion_readout": "pooled"})
        build_model(method, hp, 3, arch=None)          # default is fine


def test_build_model_rejects_unknown_arch_key():
    hp = {"embed_dim": 16, "lr": 1e-4, "weight_decay": 1e-4}
    with pytest.raises(KeyError, match="unknown arch"):
        build_model("maet", hp, 3, arch={"fusion_redout": "pooled"})   # typo


def test_train_config_arch_derives_aux_heads_from_the_loss_weight():
    assert TrainConfig().arch()["aux_heads"] is False
    assert TrainConfig(aux_loss_weight=0.3).arch()["aux_heads"] is True


# --------------------------------------------------------------------------- #
#  Job.id -- resume safety
# --------------------------------------------------------------------------- #

def _base_job(**kw):
    return Job("S3", 0, 0, "maet_at", 0, "per_subject", "eeg", **kw)


def test_default_arms_do_not_change_the_job_id():
    """Every row already on disk must keep its id, or resume re-runs the world."""
    assert _base_job().id("f") == "S3|0|f|maet_at|d32_lr3e-05_wd0.0001|per_subject|eeg"


@pytest.mark.parametrize("semantics", ["repo_readme", "paper"])
def test_semantics_get_distinct_job_ids(semantics):
    assert _base_job(maet_semantics=semantics).id("f").endswith(f"|ms{semantics}")


@pytest.mark.parametrize("kw,suffix", [
    ({"fusion_readout": "pooled"}, "|frpooled"),
    ({"domain_readout": "pooled"}, "|drpooled"),
    ({"fusion_norm": True}, "|fn"),
    ({"aux_loss_weight": 0.3}, "|a0.3"),
    ({"modality_dropout": 0.15}, "|md0.15"),
    ({"tta": "bn"}, "|tbn"),
    ({"domain_training": "readme_epoch"}, "|dtreadme_epoch"),
    ({"weight_decay_scope": "all"}, "|wdall"),
])
def test_each_arm_gets_its_own_job_id(kw, suffix):
    assert _base_job(**kw).id("f").endswith(suffix)
    assert _base_job(**kw).id("f") != _base_job().id("f")


def test_arms_compose_into_distinct_ids():
    ids = {_base_job(fusion_readout="pooled").id("f"),
           _base_job(aux_loss_weight=0.3).id("f"),
           _base_job(fusion_readout="pooled", aux_loss_weight=0.3).id("f"),
           _base_job().id("f")}
    assert len(ids) == 4, "arms must not collide when combined"


# --------------------------------------------------------------------------- #
#  per_session normaliser
# --------------------------------------------------------------------------- #

class _DS:
    """Two subjects x two sessions, each session on a different offset and scale."""

    def __init__(self):
        rng = np.random.default_rng(0)
        n = 40
        self.X_eeg, self.X_eye, self.subject, self.session = [], [], [], []
        for s in (1, 2):
            for k in (0, 1):
                shift, scale = 10.0 * (s + k), 1.0 + k
                self.X_eeg.append(rng.normal(shift, scale, (n, EEG_DIM)))
                self.X_eye.append(rng.normal(shift, scale, (n, EYE_DIM)))
                self.subject.append(np.full(n, s))
                self.session.append(np.full(n, k))
        self.X_eeg = np.vstack(self.X_eeg).astype(np.float32)
        self.X_eye = np.vstack(self.X_eye).astype(np.float32)
        self.subject = np.concatenate(self.subject).astype(np.int64)
        self.session = np.concatenate(self.session).astype(np.int64)
        self.y = np.zeros(len(self.subject), dtype=np.int64)
        self.clip_id = np.ones(len(self.subject), dtype=np.int64)
        self.subject_ids = [1, 2]


def test_per_session_zeroes_each_session_not_just_each_subject():
    gpu = GpuData(_DS(), device="cpu")
    idx = torch.arange(len(gpu.y))

    by_subject, _ = gpu.normalised(idx, "per_subject")
    by_session, _ = gpu.normalised(idx, "per_session")

    for s in (1, 2):
        for k in (0, 1):
            m = (gpu.subject == s) & (gpu.session == k)
            assert abs(float(by_session[m].mean())) < 1e-3, \
                "per_session must centre every (subject, session) block"
            assert abs(float(by_session[m].std()) - 1.0) < 5e-2

    # per_subject leaves the between-session offset in place; that is the drift
    # per_session is meant to remove, so the two normalisers must differ.
    m = (gpu.subject == 1) & (gpu.session == 0)
    assert abs(float(by_subject[m].mean())) > 0.1


def test_per_session_falls_back_rather_than_leaving_raw_scale():
    """A session too short for a std estimate must still be normalised."""
    ds = _DS()
    ds.session[:1] = 7                      # one lone sample in a new session
    gpu = GpuData(ds, device="cpu")
    out, _ = gpu.normalised(torch.arange(len(gpu.y)), "per_session")
    assert torch.isfinite(out).all()
    assert abs(float(out[0].mean())) < 50.0, "lone sample was left on the raw scale"


def test_unknown_normalizer_still_raises():
    gpu = GpuData(_DS(), device="cpu")
    with pytest.raises(ValueError, match="unknown normalizer"):
        gpu.normalised(torch.arange(4), "per_planet")


# --------------------------------------------------------------------------- #
#  AdaBN
# --------------------------------------------------------------------------- #

def test_adapt_bn_moves_running_stats_towards_the_target_data():
    m = _maet()
    bns = dict((n, x) for n, x in m.named_modules() if isinstance(x, nn.BatchNorm1d))
    assert "eeg_transform.bn" in bns, "MAET is supposed to carry the input BatchNorm"

    xe = torch.randn(64, EEG_DIM) * 6.0 + 20.0        # far from the init stats
    xy = torch.randn(64, EYE_DIM)
    before = bns["eeg_transform.bn"].running_mean.clone()

    n = adapt_bn(m, xe, xy, "eeg", batch=16)

    assert not torch.allclose(before, bns["eeg_transform.bn"].running_mean), \
        "running statistics were not recomputed"
    assert n == 1, f"eeg-only exercises one branch's BN, reported {n}"
    assert all(not b.training for b in bns.values()), "BN left in train mode"
    assert not m.training, "model left in train mode after adaptation"


def test_adapt_bn_counts_only_the_layers_it_actually_reached():
    """MAET has one BN per modality branch. A unimodal pass touches one of them,
    so returning len(bns) would record an adaptation that never happened -- the
    same class of defect as a flag reaching job_id but not TrainConfig."""
    for modality, expected in (("eeg", 1), ("eye", 1), ("both", 2)):
        m = _maet()
        n = adapt_bn(m, torch.randn(32, EEG_DIM), torch.randn(32, EYE_DIM),
                     modality, batch=16)
        assert n == expected, f"{modality}: reported {n}, expected {expected}"


def test_adapt_bn_leaves_an_unreached_branch_on_its_trained_statistics():
    """Resetting a branch to (0, 1) and never re-estimating it would corrupt any
    readout that later used it."""
    m = _maet()
    eye_bn = dict(m.named_modules())["eye_transform.bn"]
    # Give it non-default statistics, as training would.
    eye_bn.running_mean.fill_(3.0)
    eye_bn.running_var.fill_(7.0)
    before_mean, before_var = eye_bn.running_mean.clone(), eye_bn.running_var.clone()

    adapt_bn(m, torch.randn(32, EEG_DIM), torch.randn(32, EYE_DIM), "eeg", batch=16)

    assert torch.allclose(eye_bn.running_mean, before_mean), "unreached BN was wiped"
    assert torch.allclose(eye_bn.running_var, before_var), "unreached BN was wiped"


def test_adapt_bn_restores_momentum():
    """momentum=None is set for order-independent averaging during adaptation.
    Leaking it would silently switch any later training to cumulative averaging."""
    m = _maet()
    bns = [x for x in m.modules() if isinstance(x, nn.BatchNorm1d)]
    before = [b.momentum for b in bns]
    assert all(b is not None for b in before)

    adapt_bn(m, torch.randn(32, EEG_DIM), torch.randn(32, EYE_DIM), "both", batch=16)

    assert [b.momentum for b in bns] == before, "momentum=None leaked past adaptation"


def test_adapt_bn_is_deterministic_regardless_of_batch_size():
    """momentum=None accumulates a true cumulative average, so the result must
    not depend on how the target data was chunked."""
    xe, xy = torch.randn(60, EEG_DIM), torch.randn(60, EYE_DIM)
    stats = []
    for batch in (10, 20, 60):
        m = _maet()
        adapt_bn(m, xe, xy, "eeg", batch=batch)
        stats.append(next(x for x in m.modules()
                          if isinstance(x, nn.BatchNorm1d)).running_mean.clone())
    for s in stats[1:]:
        assert torch.allclose(stats[0], s, atol=1e-5)


def test_adapt_bn_reports_zero_when_there_is_nothing_to_adapt():
    class NoBN(nn.Module):
        def forward(self, eeg=None, eye=None, alpha=0.0):
            return torch.zeros(eeg.size(0), N_CLASSES), None
    assert adapt_bn(NoBN(), torch.randn(4, EEG_DIM), torch.randn(4, EYE_DIM),
                    "eeg", batch=2) == 0


def test_the_transformer_may_choose_its_token_axis():
    """token_axis used to sit in the spatial family, which only vaswani could
    set, so the one model that branches on it in __init__ could not be told to
    use it. The covariance arm then ran with 1,953 channel tokens and died
    sixty times with CUDA out of memory."""
    from seedvii.models import build_model
    m = build_model("transformer", {"embed_dim": 32}, 19, eeg_dim=310,
                    arch={"token_axis": "band"})
    assert m.n_tokens == 5 and m.token_dim == 62


def test_a_covariance_width_on_the_channel_axis_is_refused_up_front():
    """1,953 tokens is 14.57 GiB in one allocation. Better a sentence than
    sixty out-of-memory failures."""
    import pytest as _pytest
    from seedvii.models import build_model
    with _pytest.raises(ValueError, match="tokens"):
        build_model("transformer", {"embed_dim": 32}, 19, eeg_dim=9765)


def test_the_same_width_is_fine_on_the_band_axis():
    from seedvii.models import build_model
    m = build_model("transformer", {"embed_dim": 32}, 19, eeg_dim=9765,
                    arch={"token_axis": "band"})
    assert m.n_tokens == 5 and m.token_dim == 1953


def test_a_model_without_tokens_still_refuses_the_flag():
    import pytest as _pytest
    from seedvii.models import build_model
    with _pytest.raises(ValueError, match="no token sequence"):
        build_model("maet", {"embed_dim": 32}, 19, eeg_dim=310,
                    arch={"token_axis": "band"})
