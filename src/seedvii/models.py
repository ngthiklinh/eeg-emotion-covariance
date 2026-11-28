"""Models.

``MAET`` is ported unchanged from ``1.py:227-511`` (which follows
github.com/935963004/MAET).  The leakage in ``1.py`` was entirely in its
training loop, not in the architecture, so the architecture is reused verbatim.

Provenance matters for the baseline table, so every entry declares whether it is
a verified reproduction.  ``verified=False`` is written into each result row so
the provenance travels with the numbers.
"""

from __future__ import annotations

import math
import warnings
from functools import partial
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:                                          # timm <= 0.8
    from timm.models.layers import DropPath, trunc_normal_

from .config import (DEPTH, EEG_DIM, EYE_DIM, MIXFFN_START, MLP_RATIO,
                     N_CLASSES, NUM_HEADS, V_VIEWS)


# =========================================================================== #
#  MAET -- ported verbatim from legacy/1.py
# =========================================================================== #

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None, relative_position_bias=None):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias,
                                  torch.zeros_like(self.v_bias, requires_grad=False),
                                  self.v_bias))
        qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale).float() @ k.float().transpose(-2, -1)
        if relative_position_bias is not None:
            attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            attn = attn.masked_fill(~mask.bool()[:, None, None, :], float("-inf"))
        attn = self.attn_drop(attn.softmax(dim=-1).type_as(x))
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, qk_scale=None,
                 drop=0.0, attn_drop=0.0, drop_path=0.0, act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, with_mixffn=False,
                 layer_scale_init_values=0.1, max_text_len=40,
                 prompt=False, prompt_len=2,
                 mixffn_unimodal=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        hidden = int(dim * mlp_ratio)
        self.norm2_text = norm_layer(dim)
        self.norm2_imag = norm_layer(dim)
        self.mlp_text = Mlp(dim, hidden, act_layer=act_layer, drop=drop)   # EEG-FFN expert
        self.mlp_imag = Mlp(dim, hidden, act_layer=act_layer, drop=drop)   # EYE-FFN expert
        self.mlp_vl = None
        if with_mixffn:
            self.mlp_vl = Mlp(dim, hidden, act_layer=act_layer, drop=drop)  # Mix-FFN
            self.norm2_vl = norm_layer(dim)
        self.gamma_1 = (nn.Parameter(layer_scale_init_values * torch.ones(dim))
                        if layer_scale_init_values is not None else 1.0)
        self.gamma_2 = (nn.Parameter(layer_scale_init_values * torch.ones(dim))
                        if layer_scale_init_values is not None else 1.0)
        self.max_text_len = max_text_len
        self.prompt_len = prompt_len
        # The released repository checks modality_type before mlp_vl, so its
        # final Mix-FFN is unreachable for EEG-only/eye-only inputs.  The paper
        # instead describes L_a adaptive blocks followed by L_m vanilla
        # mixture blocks.  Keep both behaviours as explicit, recorded arms.
        self.mixffn_unimodal = mixffn_unimodal
        self.eeg_prompt = nn.Parameter(torch.zeros(1, prompt_len, dim)) if prompt else None
        self.eye_prompt = nn.Parameter(torch.zeros(1, prompt_len, dim)) if prompt else None
        if self.eeg_prompt is not None:
            trunc_normal_(self.eeg_prompt, std=0.02)
        if self.eye_prompt is not None:
            trunc_normal_(self.eye_prompt, std=0.02)

    def forward(self, x, mask=None, modality_type=None, relative_position_bias=None):
        if modality_type == "eeg" and self.eeg_prompt is not None:
            x = torch.cat((x, self.eeg_prompt.expand(x.size(0), -1, -1)), dim=1)
        elif modality_type == "eye" and self.eye_prompt is not None:
            x = torch.cat((x, self.eye_prompt.expand(x.size(0), -1, -1)), dim=1)

        x = x + self.drop_path(self.gamma_1 * self.attn(
            self.norm1(x), mask=mask, relative_position_bias=relative_position_bias))

        if self.mlp_vl is not None and (modality_type is None or self.mixffn_unimodal):
            x = x + self.drop_path(self.gamma_2 * self.mlp_vl(self.norm2_vl(x)))
        elif modality_type == "eye":
            x = x + self.drop_path(self.gamma_2 * self.mlp_imag(self.norm2_imag(x)))
        elif modality_type == "eeg":
            x = x + self.drop_path(self.gamma_2 * self.mlp_text(self.norm2_text(x)))
        elif self.mlp_vl is None:
            x_t, x_i = x[:, :self.max_text_len], x[:, self.max_text_len:]
            x_t = x_t + self.drop_path(self.gamma_2 * self.mlp_text(self.norm2_text(x_t)))
            x_i = x_i + self.drop_path(self.gamma_2 * self.mlp_imag(self.norm2_imag(x_i)))
            x = torch.cat([x_t, x_i], dim=1)
        else:  # defensive: multimodal + mlp_vl is handled by the first branch
            raise RuntimeError("unreachable MAET FFN routing state")

        if modality_type in ("eeg", "eye") and getattr(self, f"{modality_type}_prompt") is not None:
            x = x[:, :-self.prompt_len, :]
        return x


class MultiViewEmbedding(nn.Module):
    """Released-repository multi-view variant. ``(B, D) -> (B, v, d_e)``.

    This is one shared content projection repeated across the ``v`` views plus
    ``v`` learned gates.  It is the behaviour in the released ``model.py``, not
    the literal direction of paper Eq. (1)-(3), which is implemented separately
    by :class:`PaperMultiViewEmbedding`.

    Note the single BatchNorm: it is the only BN in MAET and it sits at the
    input, which makes it the natural surface for test-time adaptation on an
    unseen subject (see docs/papers/2025-seedvii-maet.md section VI-3).
    """

    def __init__(self, input_dim, output_dim, heads):
        super().__init__()
        self.output_dim, self.heads = output_dim, heads
        self.transform1 = nn.Linear(input_dim, output_dim)              # e_i
        self.transform2 = nn.Linear(input_dim, output_dim * heads)      # gate
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        B = x.size(0)
        x1 = self.transform1(x).unsqueeze(1).repeat(1, self.heads, 1)
        x2 = self.sigmoid(self.transform2(x)).reshape(B, self.heads, self.output_dim)
        x = torch.mul(x1, x2)
        return self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)


class PaperMultiViewEmbedding(nn.Module):
    """Literal implementation of paper Eq. (1)-(3).

    Eq. (1) uses ``v`` independent content projections ``Linear_i`` and Eq. (2)
    uses one shared ``d_e``-dimensional gate.  The released repository swaps
    those roles: one repeated content projection and ``v`` separate gates.
    Both have exactly the same parameter count, so a parameter-count guard
    cannot distinguish them.
    """

    def __init__(self, input_dim, output_dim, heads):
        super().__init__()
        self.output_dim, self.heads = output_dim, heads
        self.transforms = nn.ModuleList(
            [nn.Linear(input_dim, output_dim) for _ in range(heads)])
        self.gate = nn.Linear(input_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        content = torch.stack([layer(x) for layer in self.transforms], dim=1)
        gate = self.sigmoid(self.gate(x)).unsqueeze(1)
        x = content * gate
        return self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)


class Fusion(nn.Module):
    """How the two modality summaries become one vector.

    ``sum`` is the released design, Eq. (6)-(7): a softmax over two scalars,
    one per modality, then a weighted sum.  Note what that cannot express.
    The gate is ONE NUMBER for the whole modality, so within a sample either
    EEG or eye dominates the entire representation -- no dimension can be read
    from EEG while another is read from eye.  And the combination is purely
    additive, so "region A active AND eye doing X" has no term to live in.

    The trunk already attends across modalities: multimodal input runs all 12
    tokens through one unmasked self-attention in every block.  The deficiency
    is at the readout, which is where these alternatives act.

    ``gated``     a gate per DIMENSION rather than per modality, so both
                  modalities can contribute to the same sample on different
                  dimensions.
    ``bilinear``  adds the Hadamard term, which is where a conjunction of the
                  two modalities can be represented at all.

    ``norm`` (arm A4) LayerNorms each branch before the gate. The gate is a
    linear score on two representations whose scales are never equalised --
    EEG enters from a 310-d projection and eye from a 33-d one -- so without
    it the gate is biased towards whichever branch happens to have the larger
    activations, before it has seen any evidence about which is informative.
    """

    MODES = ("sum", "gated", "bilinear")

    def __init__(self, dim, norm: bool = False, mode: str = "sum"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"fusion mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        self.norm = nn.LayerNorm(dim) if norm else nn.Identity()
        if mode == "sum":
            self.weight = nn.Parameter(torch.randn(dim, 1))
            self.softmax = nn.Softmax(1)
        elif mode == "gated":
            # Two scores per dimension, softmaxed across the modality axis, so
            # the weights still sum to 1 per dimension and the released
            # behaviour is inside the hypothesis class (a constant gate).
            self.gate = nn.Linear(2 * dim, 2 * dim)
        else:
            self.proj = nn.Linear(3 * dim, dim)

    def forward(self, eeg, eye):
        eeg, eye = self.norm(eeg), self.norm(eye)
        if self.mode == "sum":
            o = self.softmax(torch.cat([eeg @ self.weight, eye @ self.weight], dim=-1))
            return eeg * o[:, 0].unsqueeze(1) + eye * o[:, 1].unsqueeze(1)
        if self.mode == "gated":
            g = self.gate(torch.cat([eeg, eye], dim=-1))
            g = torch.softmax(g.view(g.size(0), 2, -1), dim=1)
            return eeg * g[:, 0] + eye * g[:, 1]
        return self.proj(torch.cat([eeg, eye, eeg * eye], dim=-1))


class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class MAET(nn.Module):
    """Multimodal Adaptive Emotion Transformer.

    Routing is source-explicit.  Under ``semantics='repo'`` (and
    ``'repo_readme'``), EEG-only data route through EEG-FFN in every block, as
    in the released implementation.  Under the legacy-named ``'paper'``
    profile, the first two adaptive blocks use EEG-FFN and the final mixture
    block uses Mix-FFN, following the literal architectural description.  The
    latter name means *paper equations plus documented reproduction choices*;
    it does not mean every unspecified training detail is paper-exact.
    """

    def __init__(self, eeg_dim=EEG_DIM, eye_dim=EYE_DIM, num_classes=N_CLASSES,
                 embed_dim=32, depth=DEPTH, eeg_seq_len=V_VIEWS, eye_seq_len=V_VIEWS,
                 num_heads=NUM_HEADS, mlp_ratio=MLP_RATIO, qkv_bias=True, qk_scale=None,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
                 norm_layer=None, layer_scale_init_values=0.1,
                 mixffn_start_layer_index=MIXFFN_START,
                 domain_generalization=False, num_domains=19,
                 prompt=False, prompt_len=2,
                 fusion_readout="cls", domain_readout="cls",
                 fusion_norm=False, fusion_mode="sum", aux_heads=False,
                 semantics="repo"):
        super().__init__()
        if semantics not in ("repo", "repo_readme", "paper"):
            raise ValueError(
                "semantics must be repo|repo_readme|paper, "
                f"got {semantics!r}")
        self.semantics = semantics
        # model.py's class default resolves to PyTorch's eps=1e-5, while the
        # repository README instantiates it with eps=1e-6.  The paper arm uses
        # the README value.  An explicitly supplied norm_layer remains
        # authoritative for callers that need exact custom behaviour.
        if norm_layer is None:
            eps = 1e-5 if semantics == "repo" else 1e-6
            norm_layer = partial(nn.LayerNorm, eps=eps)
        if fusion_readout not in ("cls", "pooled"):
            raise ValueError(f"fusion_readout must be cls|pooled, got {fusion_readout!r}")
        if domain_readout not in ("cls", "pooled"):
            raise ValueError(f"domain_readout must be cls|pooled, got {domain_readout!r}")
        self.fusion_readout = fusion_readout
        self.domain_readout = domain_readout
        self.aux_heads = aux_heads

        embed_cls = PaperMultiViewEmbedding if semantics == "paper" else MultiViewEmbedding
        self.eeg_transform = embed_cls(eeg_dim, embed_dim, eeg_seq_len)
        self.eye_transform = embed_cls(eye_dim, embed_dim, eye_seq_len)
        self.eeg_seq_len, self.eye_seq_len = eeg_seq_len, eye_seq_len

        self.eeg_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eeg_pos_embed = nn.Parameter(torch.zeros(1, eeg_seq_len + 1, embed_dim))
        self.eye_pos_embed = nn.Parameter(torch.zeros(1, eye_seq_len + 1, embed_dim))
        self.eeg_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        # Paper Eq. (5) divides by sqrt(d_e); the released repository divides
        # by sqrt(head_dim).  qk_scale records that ambiguity explicitly.
        if semantics == "paper" and qk_scale is None:
            qk_scale = embed_dim ** -0.5
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                  attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                  with_mixffn=(i >= mixffn_start_layer_index),
                  layer_scale_init_values=layer_scale_init_values,
                  max_text_len=eeg_seq_len + 1, prompt=prompt, prompt_len=prompt_len,
                  mixffn_unimodal=(semantics == "paper"))
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.fusion = Fusion(embed_dim, norm=fusion_norm, mode=fusion_mode)
        self.head = nn.Linear(embed_dim, num_classes)
        self.head_eeg = nn.Linear(embed_dim, num_classes)
        self.head_eye = nn.Linear(embed_dim, num_classes)

        self.domain_generalization = domain_generalization
        self.domain_classifier = None
        if domain_generalization:
            self.domain_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim), nn.GELU(),
                nn.Linear(embed_dim, num_domains))

        for p in (self.eeg_pos_embed, self.eye_pos_embed, self.eeg_cls_token,
                  self.eye_cls_token, self.eeg_type_embed, self.eye_type_embed):
            trunc_normal_(p, std=0.02)
        self.apply(self._init_weights)
        # SD-MAET: absent unless enable_stim_disentangle is called, so the
        # published model is untouched by default.
        self.proj_emo = None
        self.proj_stim = None
        self.head_clip = None
        self.last_ze = None
        self.last_zs = None
        self.sd_detach = False

    def enable_stim_disentangle(self, n_clips: int, detach: bool = False) -> None:
        """Split the pooled EEG feature into an emotion branch (read by head_eeg,
        the only path at test) and a video branch that classifies which of the
        fold's ``n_clips`` training videos a window came from. The video branch
        exists to hold video identity during training so that it stays out of the
        emotion branch; it produces no output at test."""
        d = self.head_eeg.in_features
        self.proj_emo = nn.Linear(d, d)
        self.proj_stim = nn.Linear(d, d)
        self.head_clip = nn.Linear(d, int(n_clips))
        for m in (self.proj_emo, self.proj_stim, self.head_clip):
            m.apply(self._init_weights)
        # detach: the video branch probes the trunk's video identity without
        # training the trunk to carry it.
        self.sd_detach = bool(detach)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def no_weight_decay(self):
        return {"eeg_pos_embed", "eye_pos_embed", "eeg_cls_token", "eye_cls_token",
                "eeg_type_embed", "eye_type_embed"}

    def forward(self, eeg=None, eye=None, alpha=0.0):
        if eeg is not None:
            eeg = self.eeg_transform(eeg)
            eeg_cls = self.eeg_cls_token.expand(eeg.size(0), -1, -1)
        if eye is not None:
            eye = self.eye_transform(eye)
            eye_cls = self.eye_cls_token.expand(eye.size(0), -1, -1)

        if eye is None:
            x = torch.cat((eeg_cls, eeg), dim=1)
            modality_type = "eeg"
            x = x + self.eeg_type_embed.expand(x.size(0), x.size(1), -1)
            x = x + self.eeg_pos_embed.expand(x.size(0), -1, -1)
        elif eeg is None:
            x = torch.cat((eye_cls, eye), dim=1)
            modality_type = "eye"
            x = x + self.eye_type_embed.expand(x.size(0), x.size(1), -1)
            x = x + self.eye_pos_embed.expand(x.size(0), -1, -1)
        else:
            x = torch.cat((eeg_cls, eeg, eye_cls, eye), dim=1)
            modality_type = None
            x = x + torch.cat([
                self.eeg_type_embed.expand(x.size(0), self.eeg_seq_len + 1, -1),
                self.eye_type_embed.expand(x.size(0), self.eye_seq_len + 1, -1)], dim=1)
            x = x + torch.cat([
                self.eeg_pos_embed.expand(x.size(0), -1, -1),
                self.eye_pos_embed.expand(x.size(0), -1, -1)], dim=1)

        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x, modality_type=modality_type)
        x = self.norm(x)

        # ---- readout -------------------------------------------------------
        # The published asymmetry: unimodal pools the view tokens and EXCLUDES
        # cls; multimodal uses the two cls tokens and DISCARDS all 10 view
        # tokens.  So the multimodal path throws away exactly the representation
        # the unimodal paths are trained on, and the cls tokens -- which receive
        # no gradient through the unimodal readout -- carry the whole prediction.
        # That is why eye-only (44.02 %) beats EEG+eye (41.00 %) on S3.
        # `fusion_readout="pooled"` removes the asymmetry.  Default stays "cls"
        # so the paper's architecture remains the reproducible baseline.
        if modality_type == "eeg":
            eeg_rep, eye_rep = x[:, 1:].mean(1), None
            feat = eeg_rep
            if self.proj_emo is not None:
                # SD-MAET: the emotion branch feeds the classifier; the video
                # branch is only read by the training losses.
                self.last_ze = self.proj_emo(feat)
                self.last_zs = self.proj_stim(feat.detach() if self.sd_detach else feat)
                feat = self.last_ze
            logits = self.head_eeg(feat)
        elif modality_type == "eye":
            eeg_rep, eye_rep = None, x[:, 1:].mean(1)
            feat = eye_rep
            logits = self.head_eye(feat)
        else:
            pooled_eeg = x[:, 1:self.eeg_seq_len + 1].mean(1)
            pooled_eye = x[:, self.eeg_seq_len + 2:].mean(1)
            if self.fusion_readout == "pooled":
                eeg_rep, eye_rep = pooled_eeg, pooled_eye
            else:
                eeg_rep = x[:, 0]
                eye_rep = x[:, self.eeg_seq_len + 1]
            feat = self.fusion(eeg_rep, eye_rep)
            logits = self.head(feat)

        # ---- domain adversary ---------------------------------------------
        # Published behaviour reads cls, which in EEG-only mode is a token the
        # classifier never sees (it reads x[:, 1:].mean(1)).  The reversed
        # gradient then pushes subject-invariance into a representation with no
        # path to the prediction except through shared trunk weights.
        # `domain_readout="pooled"` points the adversary at whatever the head
        # actually consumes.
        domain_logits = None
        if self.domain_generalization:
            dom_rep = feat if self.domain_readout == "pooled" else x[:, 0]
            domain_logits = self.domain_classifier(ReverseLayerF.apply(dom_rep, alpha))

        # ---- auxiliary unimodal heads (arm A2) -----------------------------
        # head_eeg and head_eye exist but receive no gradient in multimodal
        # mode.  Supervising them keeps each branch independently discriminative
        # instead of letting fusion paper over a branch that has collapsed.
        # head_eeg and head_eye are the SAME layers the unimodal paths use, and
        # those read the pooled view tokens.  So the aux loss must supervise them
        # on the pooled representation too, whatever `fusion_readout` feeds the
        # fusion gate -- otherwise `--aux-loss-weight` without
        # `--fusion-readout pooled` would train a head on the cls token and then
        # apply it to a pooled one at unimodal inference.
        aux = None
        if self.aux_heads and modality_type is None:
            aux = (self.head_eeg(pooled_eeg), self.head_eye(pooled_eye))
        return logits, domain_logits, aux


# =========================================================================== #
#  Baselines
# =========================================================================== #

class LinearEEG(nn.Module):
    """Direct 310-to-7 linear EEG classifier used as a diagnostic floor.

    This is not a claimed Table-V row.  It deliberately has no hidden width,
    activation, tokenisation, pooling, or domain branch, so it answers one
    narrow question: is linearly decodable cross-subject emotion signal already
    present in the normalized DE vector?
    """
    verified = True

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES):
        super().__init__()
        self.head = nn.Linear(in_dim, num_classes)
        self.domain_generalization = False
        self.domain_classifier = None
        self.apply(MAET._init_weights)

    def forward(self, eeg=None, eye=None, alpha=0.0):
        return self.head(eeg), None

class VanillaTransformer(nn.Module):
    """The ``Transformer [42]`` row of Table V, instantiated on DE features.

    62 channel tokens of 5 band values each, projected to ``embed_dim``; cls
    token; pre-LN blocks with a single FFN.  No multi-view gate or expert
    routing.  Table V reports only a 0.33 percentage-point ACC gap between
    this baseline (40.36%) and MAET without AT (40.69%).

    Not a verified reproduction: the paper cites ref. [42] (Vaswani et al.) with
    no architecture details for the DE-feature adaptation.
    """
    verified = False

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES, embed_dim=32,
                 depth=DEPTH, num_heads=NUM_HEADS, mlp_ratio=MLP_RATIO,
                 drop_rate=0.0, token_axis="channel",
                 domain_generalization=False, num_domains=19):
        super().__init__()
        if in_dim % 5 != 0:
            raise ValueError("expected a 5-band DE vector")
        n_chan = in_dim // 5
        # DE vector is band-major (b*62 + c), matching the C-order reshape in data.py
        self.token_axis = token_axis
        self.n_tokens, self.token_dim = ((n_chan, 5) if token_axis == "channel" else (5, n_chan))
        if self.n_tokens > MAX_TOKENS:
            raise ValueError(
                f"{self.n_tokens} tokens: attention is quadratic in this "
                f"number, and a {in_dim}-wide feature on the channel axis asks "
                f"for a {self.n_tokens}x{self.n_tokens} map per head. The "
                f"covariance representation has no electrode axis anyway --- "
                f"its 1,953 entries per band are channel PAIRS --- so tokenise "
                f"the bands instead: --token-axis band gives 5 tokens. "
                f"Sixty jobs died with CUDA out of memory before this check "
                f"existed, each asking for 14.57 GiB in one allocation.")
        self.proj = nn.Linear(self.token_dim, embed_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens + 1, embed_dim))
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(embed_dim),
                "attn": Attention(embed_dim, num_heads=num_heads, qkv_bias=True,
                                  attn_drop=drop_rate, proj_drop=drop_rate),
                "n2": nn.LayerNorm(embed_dim),
                "mlp": Mlp(embed_dim, int(embed_dim * mlp_ratio), drop=drop_rate),
            }) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.domain_generalization = domain_generalization
        self.domain_classifier = (nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(),
                                                nn.Linear(embed_dim, num_domains))
                                  if domain_generalization else None)
        trunc_normal_(self.cls, std=0.02)
        trunc_normal_(self.pos, std=0.02)
        self.apply(MAET._init_weights)

    def forward(self, eeg=None, eye=None, alpha=0.0):
        x = eeg
        B = x.size(0)
        t = x.reshape(B, 5, -1)                       # (B, band, chan)
        t = t.transpose(1, 2) if self.token_axis == "channel" else t
        x = self.proj(t)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1) + self.pos
        for blk in self.blocks:
            x = x + blk["attn"](blk["n1"](x))
            x = x + blk["mlp"](blk["n2"](x))
        x = self.norm(x)
        domain_logits = None
        if self.domain_generalization:
            domain_logits = self.domain_classifier(ReverseLayerF.apply(x[:, 0], alpha))
        return self.head(x[:, 0]), domain_logits


class GCNCA(nn.Module):
    """Graph convolution over EEG channels with channel attention.

    .. warning::
       **This is an instantiation, not a verified reproduction of ref. [38].**
       It was written before the GCNCA paper was obtained (Jiang, Zhao, Guo,
       Lu, IEEE BIBM 2021, pp. 1353-1357; read 2026-10-11, see
       docs/paper/READING_NOTES.md).  The published model uses a symmetric
       learnable adjacency with Kipf degree normalisation, batch norm after the
       input and each of two GCN layers, leaky ReLU, a softmax(WH+B) channel
       attention AFTER the graph layers, and sum pooling.  What is implemented
       here is a row-softmax learned (DGCNN-style) adjacency, squeeze-excite
       attention on the input, LayerNorm and mean pooling.  On a covariance
       input, n_chan = in_dim // 5 makes the 1,953 channel pairs the nodes.
       Every result row records ``verified: false``.

       If you obtain the authors' implementation, swap it in here -- the rest of
       the harness does not care.
    """
    verified = False

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES, embed_dim=32,
                 n_layers=2, drop_rate=0.0,
                 domain_generalization=False, num_domains=19):
        super().__init__()
        self.n_chan = in_dim // 5
        self.n_band = 5
        self.adj = nn.Parameter(torch.eye(self.n_chan) + 0.01 * torch.randn(self.n_chan, self.n_chan))
        self.se = nn.Sequential(
            nn.Linear(self.n_chan, max(4, self.n_chan // 8)), nn.GELU(),
            nn.Linear(max(4, self.n_chan // 8), self.n_chan), nn.Sigmoid())
        dims = [self.n_band] + [embed_dim] * n_layers
        self.gcn = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop_rate)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.domain_generalization = domain_generalization
        self.domain_classifier = (nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(),
                                                nn.Linear(embed_dim, num_domains))
                                  if domain_generalization else None)

    def forward(self, eeg=None, eye=None, alpha=0.0):
        B = eeg.size(0)
        x = eeg.reshape(B, self.n_band, self.n_chan).transpose(1, 2)   # (B, chan, band)
        w = self.se(x.mean(-1))                                        # channel attention
        x = x * w.unsqueeze(-1)
        a = torch.softmax(F.relu(self.adj), dim=-1)                    # row-normalised adjacency
        for layer in self.gcn:
            x = self.drop(self.act(layer(a @ x)))
        feat = self.norm(x.mean(1))
        domain_logits = None
        if self.domain_generalization:
            domain_logits = self.domain_classifier(ReverseLayerF.apply(feat, alpha))
        return self.head(feat), domain_logits


def _n_chan_for(in_dim: int, n_band: int = 5) -> Optional[int]:
    """Electrodes behind a band-major vector: DE (5 * n) or covariance (5 * n(n+1)/2)."""
    if in_dim % n_band:
        return None
    per = in_dim // n_band
    n = int(round((math.sqrt(8 * per + 1) - 1) / 2))
    if n * (n + 1) // 2 == per and per != 1 and in_dim != n_band * n:
        return n
    return None


def cov_rows(vec: torch.Tensor, n_chan: int, n_band: int = 5) -> torch.Tensor:
    """``(B, 5 * n(n+1)/2) -> (B, n, 5 * n)``: node i carries row i of every band.

    The stored layout (scripts/extract_cov.py, screen_covariance.tangent) is per
    band: the n diagonal entries, then the upper off-diagonals scaled by sqrt 2.
    The scaling is undone here, so a row is the matrix's own row.
    """
    B = vec.size(0)
    per = n_chan * (n_chan + 1) // 2
    v = vec.reshape(B, n_band, per)
    iu = torch.triu_indices(n_chan, n_chan, 1, device=vec.device)
    m = vec.new_zeros(B, n_band, n_chan, n_chan)
    idx = torch.arange(n_chan, device=vec.device)
    m[:, :, idx, idx] = v[:, :, :n_chan]
    off = v[:, :, n_chan:] / math.sqrt(2.0)
    m[:, :, iu[0], iu[1]] = off
    m[:, :, iu[1], iu[0]] = off
    return m.permute(0, 2, 1, 3).reshape(B, n_chan, n_band * n_chan)


class GCNCABIBM(nn.Module):
    """GCNCA as published: Jiang, Zhao, Guo and Lu, "Discriminating Surprise and
    Anger from EEG and Eye Movements with a Graph Network", IEEE BIBM 2021,
    pp. 1353-1357, Section III-C (read in full; docs/paper/READING_NOTES.md).

    One node per electrode. On DE a node carries its five band values, as in
    the paper. On covariance a node carries its own row of every band's
    tangent-space matrix (``cov_rows``), which keeps the electrode axis; the
    paper has no covariance input, so that is this project's choice
    (docs/port/PREREG.md, A6).

    From the paper: a learnable SYMMETRIC adjacency, Kipf normalisation
    D^-1/2 (A + I) D^-1/2, two GCN layers, batch norm after the input and after
    each GCN layer, leaky ReLU, channel attention after the graph layers,
    softmax(W H + B) applied elementwise to H, sum pooling and one linear
    layer. Not stated there and fixed in A6: A starts at the identity, the
    degree is taken from absolute row sums (as RGNN here), the attention
    softmax runs over the node axis, and there is no dropout.

    .. warning:: Built from the paper, not from the authors' code; every row
       records ``verified: false``.
    """
    verified = False

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES, embed_dim=32,
                 n_layers=2, n_band=5):
        super().__init__()
        if in_dim % n_band == 0 and _n_chan_for(in_dim, n_band) is None:
            self.n_chan, self.node_dim, self.cov = in_dim // n_band, n_band, False
        elif _n_chan_for(in_dim, n_band) is not None:
            n = _n_chan_for(in_dim, n_band)
            self.n_chan, self.node_dim, self.cov = n, n_band * n, True
        else:
            raise ValueError(f"in_dim={in_dim} is neither {n_band} x n (DE) nor "
                             f"{n_band} x n(n+1)/2 (covariance): no electrode axis")
        self.n_band = n_band
        n = self.n_chan
        self.adj_w = nn.Parameter(torch.eye(n))
        self.bn_in = nn.BatchNorm1d(self.node_dim)
        dims = [self.node_dim] + [embed_dim] * n_layers
        self.gcn = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(embed_dim) for _ in range(n_layers)])
        self.att_w = nn.Parameter(torch.empty(n, n))
        nn.init.xavier_uniform_(self.att_w)
        self.att_b = nn.Parameter(torch.zeros(n, embed_dim))
        self.head = nn.Linear(embed_dim, num_classes)

    def norm_adj(self) -> torch.Tensor:
        a = (self.adj_w + self.adj_w.T) / 2 + torch.eye(self.n_chan, device=self.adj_w.device)
        d = a.abs().sum(1).clamp_min(1e-6).rsqrt()
        return d[:, None] * a * d[None, :]

    @staticmethod
    def _bn(bn, x):                     # BatchNorm1d over (B, nodes, feat)
        return bn(x.transpose(1, 2)).transpose(1, 2)

    def attention_weights(self, h: torch.Tensor) -> torch.Tensor:
        return torch.softmax(torch.einsum("ij,bjd->bid", self.att_w, h) + self.att_b, dim=1)

    def forward(self, eeg=None, eye=None, alpha=0.0):
        B = eeg.size(0)
        if self.cov:
            x = cov_rows(eeg, self.n_chan, self.n_band)
        else:
            x = eeg.reshape(B, self.n_band, self.n_chan).transpose(1, 2)
        x = self._bn(self.bn_in, x)
        a = self.norm_adj()
        for layer, bn in zip(self.gcn, self.bns):
            x = F.leaky_relu(self._bn(bn, layer(torch.einsum("ij,bjd->bid", a, x))))
        x = self.attention_weights(x) * x
        return self.head(x.sum(1)), None


class HCNN(nn.Module):
    """Li, Zhang and He, "Hierarchical Convolutional Neural Networks for
    EEG-Based Emotion Recognition" (Cognitive Computation, 2018), on this
    harness's features.

    The DE values of the 62 electrodes are scattered onto the scalp's own 9 x 9
    placement, a zero row and column are inserted between every pair and a
    one-cell zero frame is added, giving the 20 x 20 sparse map the paper
    specifies. No interpolation: the paper declines it explicitly, to keep the
    map sparse. The network is then their section V-C, layer for layer:

        C1  conv 5x5, stride 1, 6 maps    ->  6 x 16 x 16
        S1  max pool 2                    ->  6 x 8 x 8
        C2  conv 3x3, stride 1, 16 maps   -> 16 x 6 x 6
        S2  max pool 2                    -> 16 x 3 x 3
        FC  144 -> C

    with sigmoid activations, as stated.

    .. warning::
       **This is an instantiation from the paper, not the authors' code.**
       Every row records ``verified: false``, and two departures are
       deliberate:

       * **One network, five input channels, instead of five networks.** The
         paper trains a separate HCNN per frequency band and reports each
         band's accuracy. This harness hands a model one feature vector, so the
         five bands enter as five input channels of C1 --- the minimal
         adaptation, and the one that gives the model the same information. To
         run the paper's per-band networks instead, pass ``band``.
       * **The optimiser is this harness's, not theirs.** They report learning
         rate 1, batch 50 and 600 epochs in MATLAB; those belong to a different
         training stack and are not transferable. Only the architecture is
         theirs.

       ``embed_dim`` is not a parameter of this model: its widths are fixed by
       the paper. Sweeping the hyper-parameter grid therefore measures the same
       network under three embedding widths, so fix a position rather than
       reporting a grid mean.
    """
    verified = False

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES, cells=None,
                 height=20, width=20, n_band=5, band=None, drop_rate=0.0,
                 domain_generalization=False, num_domains=19):
        super().__init__()
        if cells is None:
            raise ValueError(
                "HCNN needs the electrode grid; build_model reads it from the "
                "montage file so a montage/feature mismatch is visible rather "
                "than silently mapped onto the wrong scalp positions.")
        n_chan = len(cells)
        if in_dim != n_chan * n_band:
            raise ValueError(
                f"HCNN input is {n_chan} electrodes x {n_band} bands = "
                f"{n_chan * n_band}, but this feature is {in_dim} wide. The map "
                f"is a picture of the scalp; a covariance vector has no "
                f"electrode axis to draw on it.")
        if band is not None and not 1 <= band <= n_band:
            raise ValueError(f"band must be 1..{n_band} or None, got {band}")
        self.n_chan, self.n_band, self.band = n_chan, n_band, band
        self.height, self.width = height, width
        idx = torch.tensor([r * width + c for r, c in cells], dtype=torch.long)
        self.register_buffer("_cells", idx)
        in_ch = 1 if band is not None else n_band
        self.c1 = nn.Conv2d(in_ch, 6, kernel_size=5, stride=1)
        self.c2 = nn.Conv2d(6, 16, kernel_size=3, stride=1)
        self.pool = nn.MaxPool2d(2)
        self.act = nn.Sigmoid()
        self.drop = nn.Dropout(drop_rate)
        with torch.no_grad():
            n_flat = self._trunk(torch.zeros(1, in_ch, height, width)).shape[1]
        self.head = nn.Linear(n_flat, num_classes)
        self.domain_generalization = domain_generalization
        self.domain_classifier = (nn.Sequential(nn.Linear(n_flat, n_flat), nn.ReLU(),
                                                nn.Linear(n_flat, num_domains))
                                  if domain_generalization else None)

    def _trunk(self, x):
        x = self.pool(self.act(self.c1(x)))
        x = self.pool(self.act(self.c2(x)))
        return x.flatten(1)

    def maps(self, eeg):
        """``(B, bands, H, W)``: the sparse DE map the paper's Fig. 1 draws."""
        B = eeg.size(0)
        x = eeg.reshape(B, self.n_band, self.n_chan)
        if self.band is not None:
            x = x[:, self.band - 1:self.band]
        out = eeg.new_zeros(B, x.size(1), self.height * self.width)
        out.scatter_(2, self._cells.view(1, 1, -1).expand(B, x.size(1), -1), x)
        return out.view(B, x.size(1), self.height, self.width)

    def forward(self, eeg=None, eye=None, alpha=0.0):
        feat = self._trunk(self.maps(eeg))
        domain_logits = None
        if self.domain_generalization:
            domain_logits = self.domain_classifier(ReverseLayerF.apply(feat, alpha))
        return self.head(self.drop(feat)), domain_logits


#: RGNN's published dropout at the output layer, and its layer count
#: (Zhong et al., TAFFC 2022, section 5.3).  They are constants of the model,
#: not of this harness, so they are not routed through --drop-rate: an arm that
#: changed them would not be RGNN.
RGNN_DROP = 0.7
RGNN_LAYERS = 2


class RGNN(nn.Module):
    """Zhong, Wang and Miao, "EEG-Based Emotion Recognition Using Regularized
    Graph Neural Networks" (IEEE TAFFC 2022), on this harness's features.

    The model is a simple graph convolution (SGC) over the 62 electrodes with a
    learnable symmetric adjacency, eq. (12):

        Z = S^L X W,   p = softmax(sum_nodes(relu(Z)) W_O)

    ``S`` is the symmetrically normalised adjacency, and the degree matrix is
    built from ``|A|`` because the global entries are negative by construction.
    The adjacency is initialised from scalp geometry --- local
    ``min(1, delta/d^2)`` and nine left-right pairs set to that value minus one
    --- and is then free to move, penalised by ``alpha * ||A||_1`` (eq. 11).

    .. warning::
       **This is an instantiation from the paper, not the authors' code, and
       two of their three components are deliberately absent.** Every row is
       recorded ``verified: false``.

       * **NodeDAT is not reproduced.** Their node-wise domain adversarial
         training classifies each node as source or target and needs the
         *unlabelled test subject's* windows inside the training loop. This
         harness's cells hand the model nothing from the test subject, so
         reproducing NodeDAT would change the protocol every other arm is
         measured under. ``domain_generalization=True`` instead runs this
         project's usual adversary over the *training* subjects, which is a
         different regulariser and is reported as one.
       * **EmotionDL is not reproduced.** Their label distribution is derived
         from where four SEED-IV emotions sit on the valence-arousal plane
         (eq. 16). SEED-VII has seven, and the paper gives no distribution for
         them; inventing one would be inventing the result it produces. Their
         own ablation attributes the larger share of the gain to the adjacency,
         which is reproduced here.

    The input must be the 62-channel band feature: the adjacency is 62x62 and a
    feature with a different channel count is a different graph, so it is
    refused rather than reshaped.
    """
    verified = False

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES, embed_dim=32,
                 n_layers=RGNN_LAYERS, drop_rate=RGNN_DROP, adj=None,
                 l1=0.0, n_band=5, domain_generalization=False, num_domains=19):
        super().__init__()
        if adj is None:
            raise ValueError(
                "RGNN needs its initial adjacency; build_model reads it from "
                "the montage file so that a montage/feature mismatch is "
                "visible rather than silently replaced by a random graph.")
        n_chan = adj.shape[0]
        if in_dim != n_chan * n_band:
            raise ValueError(
                f"RGNN input is {n_chan} channels x {n_band} bands = "
                f"{n_chan * n_band}, but this feature is {in_dim} wide. The "
                f"adjacency is a graph over electrodes; a covariance vector "
                f"has no electrode axis to put on its nodes.")
        self.n_chan, self.n_band, self.n_layers = n_chan, n_band, n_layers
        # Symmetric by construction, as the paper's n(n+1)/2 parameterisation
        # is: the lower triangle is stored and mirrored, so a gradient step
        # cannot make A asymmetric.
        idx = torch.tril_indices(n_chan, n_chan)
        self.register_buffer("_tril", idx)
        a0 = torch.as_tensor(adj, dtype=torch.float32)
        self.adj_tril = nn.Parameter(a0[idx[0], idx[1]].clone())
        self.W = nn.Linear(n_band, embed_dim, bias=False)
        self.drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(embed_dim, num_classes)
        self.l1 = float(l1)
        self.domain_generalization = domain_generalization
        self.domain_classifier = (nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(),
                                                nn.Linear(embed_dim, num_domains))
                                  if domain_generalization else None)

    def adjacency(self) -> torch.Tensor:
        """The current symmetric ``A``."""
        a = torch.zeros(self.n_chan, self.n_chan, device=self.adj_tril.device,
                        dtype=self.adj_tril.dtype)
        i, j = self._tril
        a = a.index_put((i, j), self.adj_tril)
        return a + a.T - torch.diag(torch.diagonal(a))

    def _normalised(self) -> torch.Tensor:
        """``S = D^{-1/2} A D^{-1/2}``, with ``D`` from ``|A|`` (eq. 12's note)."""
        a = self.adjacency()
        d = a.abs().sum(-1).clamp_min(1e-6).pow(-0.5)
        return d.unsqueeze(1) * a * d.unsqueeze(0)

    def regularization(self) -> torch.Tensor:
        """``alpha * ||A||_1`` from eq. (11), added by the training loop."""
        return self.l1 * self.adjacency().abs().sum()

    def forward(self, eeg=None, eye=None, alpha=0.0):
        B = eeg.size(0)
        x = eeg.reshape(B, self.n_band, self.n_chan).transpose(1, 2)   # (B, chan, band)
        s = self._normalised()
        z = self.W(x)
        for _ in range(self.n_layers):
            z = s @ z
        feat = F.relu(z).sum(1)                                        # sum pooling
        domain_logits = None
        if self.domain_generalization:
            domain_logits = self.domain_classifier(ReverseLayerF.apply(feat, alpha))
        return self.head(self.drop(feat)), domain_logits


#: Above this many tokens, attention's quadratic map is the whole memory
#: budget rather than a detail. 62 electrodes are fine; the 1,953 channel pairs
#: of one covariance band are not.
MAX_TOKENS = 512

#: Vaswani et al. 2017, section 5.4.  Applied to every sub-layer output and to
#: the embedding + positional-encoding sum.
VASWANI_PDROP = 0.1


class Vaswani2017Encoder(nn.Module):
    """The encoder of "Attention Is All You Need" (Vaswani et al., 2017),
    instantiated on DE features.

    The encoder core follows the architectural choices explicitly stated in the
    paper.  This separates it from the ``transformer`` baseline above, a modern
    ViT-style network that differs from the 2017 design in several ways:

    =========================  ==========================  ====================
    paper                      here                        ``transformer``
    =========================  ==========================  ====================
    post-LN (S3.1)             ``LN(x + Drop(Sub(x)))``    pre-LN
    sinusoidal PE (S3.5)       fixed, non-learned buffer   learned table
    ReLU FFN (S3.3, eq. 2)     ``ReLU``, d_ff = 4*d_model  GELU
    h = 8 (S3.2.2)             8                           4
    N = 6 (S3.1)               6                           3
    P_drop = 0.1 (S5.4)        0.1                         0.0
    =========================  ==========================  ====================

    The paper scales learned discrete-token embeddings by ``sqrt(d_model)`` in
    section 3.4.  Here that scaling is carried over to a learned projection of
    continuous DE features; this is an adaptation, not a paper-specified fact.

    Other adaptations the paper does not cover, since it describes a seq2seq
    translation model and this is an EEG classifier: ``d_model`` is selected
    from the SEED-VII search space rather than fixed at 512, the decoder is
    dropped, and a cls token is prepended whose final state feeds a linear head.
    Post-LN needs no final LayerNorm -- every layer already ends in one.

    **Tokenisation is the substantive adaptation.** 62 ordered channel tokens
    contain 5 band values each, so attention can distinguish channel positions.
    The sinusoidal index is not a physical scalp-distance encoding and must not
    be interpreted as montage geometry. MAET instead projects the whole
    flattened 310-vector through one Linear.

    This is **not** a reproduction of Table V's ``Transformer [42]`` row
    (40.36%).  The SEED-VII paper cites Vaswani with no description of how it
    was adapted to DE features, so that number is not a target this class aims
    at, and ``verified`` stays False.
    """
    verified = False

    @staticmethod
    def _sinusoidal(n_pos: int, dim: int) -> torch.Tensor:
        """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(...)."""
        pe = torch.zeros(n_pos, dim)
        pos = torch.arange(n_pos, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)[:, : pe[:, 1::2].size(1)]
        return pe.unsqueeze(0)

    def __init__(self, in_dim=EEG_DIM, num_classes=N_CLASSES, embed_dim=32,
                 depth=6, num_heads=8, mlp_ratio=4.0,
                 drop_rate=VASWANI_PDROP, token_axis="channel",
                 domain_generalization=False, num_domains=19,
                 attn_bias=None, eye_mode="none", eye_dim=EYE_DIM):
        super().__init__()
        if eye_mode not in EYE_MODES:
            raise ValueError(f"eye_mode must be one of {EYE_MODES}, got {eye_mode!r}")
        if eye_mode == "gate" and token_axis != "channel":
            raise ValueError(
                "eye_mode='gate' weights electrodes, so it needs token_axis='channel'; "
                "with token_axis='band' there are no electrode tokens to weight")
        if in_dim % 5 != 0:
            raise ValueError("expected a 5-band DE vector")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"d_model ({embed_dim}) must divide by h ({num_heads}); section "
                f"3.2.2 sets d_k = d_v = d_model / h")
        n_chan = in_dim // 5
        self.token_axis = token_axis
        self.n_tokens, self.token_dim = ((n_chan, 5) if token_axis == "channel"
                                         else (5, n_chan))

        self.proj = nn.Linear(self.token_dim, embed_dim)
        self.embed_scale = math.sqrt(embed_dim)          # section 3.4
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Fixed, not learned. Registered as a buffer so .to(device) carries it
        # and it is excluded from the optimizer.
        self.register_buffer("pe", self._sinusoidal(self.n_tokens + 1, embed_dim),
                             persistent=False)
        self.drop = nn.Dropout(drop_rate)

        # RGNN's spatial prior, entered as an additive attention bias:
        #   softmax(QK^T/sqrt(d) + gamma * B)
        #
        # gamma is learnable and starts at ZERO, so the model begins exactly as
        # the unbiased encoder and has to learn to switch the prior on. The
        # final gamma is then the measurement: it says how much the model
        # wanted the geometry, and a gamma that stays near zero says it wanted
        # none.
        #
        # Starting at 1 was the first design and measurement rejected it. At
        # initialisation the attention logits have sd 7.1e-3 while the
        # adjacency has sd 2.5e-1 -- 35x larger. gamma=1 does not blend a prior
        # with the data, it replaces the data with a fixed graph and makes the
        # model climb back out.
        #
        # Note what the prior can and cannot reach. The class token has no
        # scalp position, so its row and column are zero, so its attention
        # weights are untouched -- and softmax is shift-invariant within a row,
        # so a constant there would be a no-op anyway. The prior therefore
        # shapes channel-to-channel mixing and reaches the cls readout only
        # through the values it aggregates.
        self.attn_gamma = None
        if attn_bias is not None:
            n = self.n_tokens + 1
            if tuple(attn_bias.shape) != (n, n):
                raise ValueError(
                    f"attn_bias must be ({n}, {n}) to cover the cls token plus "
                    f"{self.n_tokens} channel tokens, got {tuple(attn_bias.shape)}")
            self.register_buffer("attn_bias", attn_bias.float(), persistent=False)
            self.attn_gamma = nn.Parameter(torch.zeros(depth))
        else:
            self.attn_bias = None

        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                # Section 5.4 specifies residual dropout on the sub-layer output,
                # implemented by drop1/drop2 below.  It does not specify a second
                # dropout on attention weights or inside the FFN, so those remain
                # zero here.  The projection equations in section 3.2.2 show
                # matrices only; qkv_bias=False avoids importing MAET's asymmetric
                # q/v-only bias into this diagnostic architecture.
                "attn": Attention(embed_dim, num_heads=num_heads, qkv_bias=False,
                                  attn_drop=0.0, proj_drop=0.0),
                "drop1": nn.Dropout(drop_rate),
                "n1": nn.LayerNorm(embed_dim),
                "mlp": Mlp(embed_dim, int(embed_dim * mlp_ratio),
                           act_layer=nn.ReLU, drop=0.0),
                "drop2": nn.Dropout(drop_rate),
                "n2": nn.LayerNorm(embed_dim),
            }) for _ in range(depth)
        ])
        self.head = nn.Linear(embed_dim, num_classes)

        self.domain_generalization = domain_generalization
        self.domain_classifier = (nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(),
                                                nn.Linear(embed_dim, num_domains))
                                  if domain_generalization else None)
        trunc_normal_(self.cls, std=0.02)
        self.apply(MAET._init_weights)

        # Eye conditioning, EEG-primary by construction.
        #
        #   gate  the eye signal produces one weight per electrode, per sample,
        #         and scales that electrode's token: the eye decides how much
        #         each region of the scalp is trusted, and has NO other route
        #         to the classifier.
        #   late  the conventional comparison: an eye embedding added to the
        #         readout. It differs from 'gate' in exactly that respect.
        #
        # Both start as exact no-ops -- last layer zero-initialised, so the gate
        # is 1 + tanh(0) = 1 and the late term is 0 -- and so begin as the
        # EEG-only model, which has to learn to use the eye at all. A gain
        # cannot come from a different starting point, and a branch the model
        # does not want stays inert instead of hurting.
        #
        # Built after the backbone's initialisation and inside a forked RNG, so
        # choosing an eye mode changes neither the backbone's initial weights nor
        # the random stream the training loop draws from afterwards. Same seed,
        # same backbone, same data order: whatever differs between modes comes
        # from the eye branch.
        self.eye_mode = eye_mode
        self.eye_net = None
        self.last_gate = None
        if eye_mode != "none":
            out = self.n_tokens if eye_mode == "gate" else embed_dim
            with torch.random.fork_rng(devices=[]):
                net = nn.Sequential(nn.Linear(eye_dim, embed_dim), nn.ReLU(),
                                    nn.Linear(embed_dim, out))
                net.apply(MAET._init_weights)
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
            self.eye_net = net

    def no_weight_decay(self):
        return {"cls", "attn_gamma"}

    def forward(self, eeg=None, eye=None, alpha=0.0):
        if eeg is None:
            # Modality dropout's EEG-dropped step. Late fusion adds the eye at
            # the readout, so the eye still reaches the classifier without the
            # electrodes; the gate multiplies the EEG tokens and, with no EEG,
            # carries nothing.
            if self.eye_mode != "late" or eye is None or self.domain_generalization:
                raise ValueError("Vaswani2017Encoder is EEG-primary: only --eye-mode "
                                 "late, without a domain head, can run a step with "
                                 "the EEG dropped")
            return self.head(self.eye_net(eye)), None
        x = eeg
        B = x.size(0)
        t = x.reshape(B, 5, -1)                       # (B, band, chan), band-major
        t = t.transpose(1, 2) if self.token_axis == "channel" else t
        x = self.proj(t) * self.embed_scale           # section 3.4
        self.last_gate = None
        if self.eye_mode == "gate" and eye is not None:
            # In (0, 2): an electrode can be muted or doubled, never inverted.
            # Applied before the position code, so a muted electrode keeps its
            # identity (its PE) and loses only its content.
            gate = 1.0 + torch.tanh(self.eye_net(eye))
            self.last_gate = gate.detach()
            x = x * gate.unsqueeze(-1)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1)
        x = self.drop(x + self.pe[:, : x.size(1)].to(x.dtype))

        for i, blk in enumerate(self.blocks):
            bias = (self.attn_gamma[i] * self.attn_bias
                    if self.attn_gamma is not None else None)
            # LayerNorm(x + Sublayer(x)) -- section 3.1, post-LN.
            x = blk["n1"](x + blk["drop1"](blk["attn"](
                x, relative_position_bias=bias)))
            x = blk["n2"](x + blk["drop2"](blk["mlp"](x)))

        domain_logits = None
        if self.domain_generalization:
            domain_logits = self.domain_classifier(ReverseLayerF.apply(x[:, 0], alpha))
        feat = x[:, 0]
        if self.eye_mode == "late" and eye is not None:
            feat = feat + self.eye_net(eye)
        return self.head(feat), domain_logits


# =========================================================================== #
#  Registry
# =========================================================================== #

#: method -> builder(hp, num_domains, prompt, reg, arch) -> nn.Module
#: ``arch`` carries the readout/fusion arms.  Only MAET understands them; the
#: two baselines ignore it, and build_model refuses a non-default ``arch`` for
#: them rather than recording a distinct job_id while measuring the default.
def _fusion_only(arch):
    """The keys MAET's constructor actually takes.

    MAET is built by splatting the arch dict straight in (``**ar``), so every
    key added to ARCH_DEFAULTS for another model family would land on its
    signature as an unexpected keyword.  Filtering here rather than widening
    MAET keeps the failure a build error in one place instead of 59.
    """
    return {k: v for k, v in arch.items() if k in FUSION_ARCH_KEYS}


_TORCH_METHODS = {
    "linear":      lambda hp, k, pr, rg, ar: LinearEEG(in_dim=ar["_eeg_dim"],
                                                   num_classes=ar["_num_classes"]),
    "maet":        lambda hp, k, pr, rg, ar: MAET(eeg_dim=ar["_eeg_dim"],
                                                  num_classes=ar["_num_classes"],
                                                  embed_dim=hp["embed_dim"],
                                                  domain_generalization=False, prompt=pr,
                                                  **rg, **_fusion_only(ar)),
    "maet_at":     lambda hp, k, pr, rg, ar: MAET(eeg_dim=ar["_eeg_dim"],
                                                  num_classes=ar["_num_classes"],
                                                  embed_dim=hp["embed_dim"],
                                                  domain_generalization=True, num_domains=k,
                                                  prompt=pr, **rg, **_fusion_only(ar)),
    # token_axis reaches it: the constructor branches on it, and leaving it out
    # of this line was why --token-axis band could not rescue the covariance arm.
    "transformer": lambda hp, k, pr, rg, ar: VanillaTransformer(
        in_dim=ar["_eeg_dim"], embed_dim=hp["embed_dim"], drop_rate=rg["drop_rate"],
        token_axis=ar["token_axis"], num_classes=ar["_num_classes"]),
    "gcnca":       lambda hp, k, pr, rg, ar: GCNCA(
        in_dim=ar["_eeg_dim"], embed_dim=hp["embed_dim"], drop_rate=rg["drop_rate"]),
    # A6: no dropout in the published model, so --drop-rate does not reach it.
    "gcnca_bibm":  lambda hp, k, pr, rg, ar: GCNCABIBM(
        in_dim=ar["_eeg_dim"], embed_dim=hp["embed_dim"]),
    # RGNN keeps its own dropout and layer count: they are the published model,
    # not knobs of this harness. --drop-rate does not reach it.
    "rgnn":        lambda hp, k, pr, rg, ar: RGNN(
        in_dim=ar["_eeg_dim"], embed_dim=hp["embed_dim"], adj=ar["_rgnn_adj"],
        l1=float(ar["rgnn_l1"])),
    # HCNN's widths are the paper's, so embed_dim does not reach it.
    "hcnn":        lambda hp, k, pr, rg, ar: HCNN(
        in_dim=ar["_eeg_dim"], cells=ar["_grid_cells"], height=ar["_grid_h"],
        width=ar["_grid_w"], band=ar["hcnn_band"], drop_rate=rg["drop_rate"]),
    "hcnn_at":     lambda hp, k, pr, rg, ar: HCNN(
        in_dim=ar["_eeg_dim"], cells=ar["_grid_cells"], height=ar["_grid_h"],
        width=ar["_grid_w"], band=ar["hcnn_band"], drop_rate=rg["drop_rate"],
        domain_generalization=True, num_domains=k),
    "rgnn_at":     lambda hp, k, pr, rg, ar: RGNN(
        in_dim=ar["_eeg_dim"], embed_dim=hp["embed_dim"], adj=ar["_rgnn_adj"],
        l1=float(ar["rgnn_l1"]), domain_generalization=True, num_domains=k),
    # `or VASWANI_PDROP`: the paper's P_drop is 0.1, but --drop-rate defaults to
    # 0.0 for MAET's sake, and a silent 0.0 here would not be the 2017 model.
    # Consequence, stated rather than hidden: drop_rate=0 is not expressible for
    # this method; pass a small value like 1e-6 if you ever want it off.
    "vaswani":     lambda hp, k, pr, rg, ar: Vaswani2017Encoder(
        embed_dim=hp["embed_dim"], drop_rate=rg["drop_rate"] or VASWANI_PDROP,
        token_axis=ar["token_axis"], attn_bias=ar["_attn_bias"],
        eye_mode=ar["eye_mode"]),
    "vaswani_at":  lambda hp, k, pr, rg, ar: Vaswani2017Encoder(
        embed_dim=hp["embed_dim"], drop_rate=rg["drop_rate"] or VASWANI_PDROP,
        token_axis=ar["token_axis"], attn_bias=ar["_attn_bias"],
        eye_mode=ar["eye_mode"], domain_generalization=True, num_domains=k),
}

#: Architecture-arm defaults from the released implementation.  The full
#: training protocol still contains paper-unspecified reproduction choices, so
#: retaining these defaults must not be called an exact paper reproduction.
ARCH_DEFAULTS = {
    "fusion_readout": "cls",
    "domain_readout": "cls",
    "fusion_norm": False,
    # Readout family for the multimodal path. 'sum' is the released
    # Eq. (6)-(7): one scalar per modality, which cannot represent a
    # cross-modal conjunction -- see tests/test_fusion_modes.py.
    "fusion_mode": "sum",
    "aux_heads": False,
    # 'repo' preserves every historical row. 'repo_readme' changes only
    # LayerNorm eps to 1e-6; 'paper' follows the equations where they differ
    # from model.py.  None is silently called the published implementation.
    "semantics": "repo",
    # Spatial family.  Only the channel-token encoder can honour these: MAET's
    # MultiViewEmbedding maps (B, 310) -> (B, v, d_e), so its 5 tokens are
    # learned views of the WHOLE vector and the 62 electrodes are gone after
    # the first Linear.  There is no channel axis there to hang a prior on.
    #: None | 'rgnn' -- RGNN's min(1, delta/d^2) as an additive attention bias.
    "spatial_prior": None,
    "spatial_delta": 0.06,
    #: 'channel' = 62 tokens of 5 bands; 'band' = 5 tokens of 62 channels.
    #: Same parameter count, so this isolates keeping the spatial axis.
    "token_axis": "channel",
    #: Where to read channel_62_pos.locs from when spatial_prior is set.
    "montage_path": None,
    # RGNN eq. (11): alpha on ||A||_1.  Zero leaves the adjacency unpenalised,
    # which is the paper's own ablation row, so it is a stated default.
    "rgnn_l1": 0.0,
    # delta for min(1, delta/d^2) on THIS montage's unit-sphere coordinates.
    # scripts/calibrate_delta.py reports the value meeting RGNN's own 20 %
    # density criterion; the published 5 belongs to their coordinate scale.
    "rgnn_delta": 0.06,
    #: None = the five bands as five input channels (this harness's feature is
    #: one vector); 1..5 = the paper's separate per-band network.
    "hcnn_band": None,
    #: Eye conditioning of the channel-token encoder: 'none' | 'late' | 'gate'.
    "eye_mode": "none",
}

#: The eye-conditioning modes the channel-token encoder understands.
EYE_MODES = ("none", "late", "gate")

#: Which arch family each model can actually honour.  Accepting a flag and
#: ignoring it records a distinct job_id while measuring the default -- the bug
#: class that hid three earlier defects in this project.
FUSION_ARCH_KEYS = ("fusion_readout", "domain_readout", "fusion_norm",
                    "fusion_mode", "aux_heads", "semantics")
#: The scalp-geometry prior: only the channel-token encoder can carry it as an
#: additive attention bias.
SPATIAL_ARCH_KEYS = ("spatial_prior", "spatial_delta", "montage_path")
#: Which axis becomes the token sequence.  Separated from the prior above
#: because ``transformer`` plainly consumes it -- its constructor branches on
#: it -- while the old single family refused it for that model and left the
#: covariance arm with 1,953 tokens and no way to say otherwise.
TOKEN_ARCH_KEYS = ("token_axis",)
#: Models whose forward pass reads TOKEN_ARCH_KEYS.
TOKENISING_METHODS = ("transformer", "vaswani", "vaswani_at")
#: RGNN's own constants.  ``montage_path`` is shared with the spatial family:
#: RGNN reads the same file for a different purpose -- its graph rather than an
#: attention bias -- so it is exempted from the spatial refusal below instead of
#: being duplicated under another name.
RGNN_ARCH_KEYS = ("rgnn_l1", "rgnn_delta")
#: HCNN's only arm: which frequency band's own network to build.  ``None`` is
#: the five-input-channel adaptation this harness needs; 1..5 is the paper's
#: per-band network.
HCNN_ARCH_KEYS = ("hcnn_band",)
EYE_COND_KEYS = ("eye_mode",)


def check_eye_modality(method, modality, eye_mode="none", modality_dropout=0.0):
    """Refuse every combination that would record one thing and measure another.

    The case that prompted it: Vaswani2017Encoder.forward began ``x = eeg`` and
    never read ``eye``, while train.py passes the eye data whenever
    --modality both is set. A vaswani run with --modality both therefore wrote
    '|both' into its job_id and measured EEG only.
    """
    channel = method in ("vaswani", "vaswani_at")
    if not channel:
        if eye_mode != "none":
            raise ValueError(f"--eye-mode {eye_mode}: {method} has no channel-token "
                             f"EEG path for the eye to condition")
        return
    if modality == "eye":
        raise ValueError(f"{method} is EEG-primary and has no eye-only path")
    if modality == "both" and eye_mode == "none":
        raise ValueError(f"{method} with --modality both and --eye-mode none would "
                         f"receive the eye data and ignore it: a distinct job_id "
                         f"measuring EEG only. Pass --eye-mode late or gate.")
    if eye_mode != "none" and modality != "both":
        raise ValueError(f"--eye-mode {eye_mode} needs --modality both")
    if eye_mode != "none" and modality_dropout:
        # Modality dropout drops the EEG on some steps. Late fusion still has a
        # path there (the eye at the readout); the gate does not.
        if eye_mode != "late":
            raise ValueError(f"--modality-dropout with --eye-mode {eye_mode}: the eye "
                             f"gate multiplies the EEG tokens, so an EEG-dropped step "
                             f"has no path to the classifier. Use --eye-mode late.")
        if method != "vaswani":
            raise ValueError(f"--modality-dropout with {method}: its domain head reads "
                             f"the EEG summary token, which an EEG-dropped step lacks")

#: Not implemented.  Each needs details the SEED-VII paper does not provide.
#: ``rgnn`` left this list once the adjacency was built from the montage file
#: the dataset ships; what it still does not reproduce (NodeDAT, EmotionDL) is
#: stated in the class docstring rather than by absence.
#: Only real method names belong here: the runner's MISSING_S3_METHODS mirrors
#: this dict, and a placeholder key would make --methods advertise a name that
#: cannot be passed. GCNCA's missing source is recorded in the GCNCA class
#: docstring and in HARNESS.md instead.
_UNIMPLEMENTED = {
    "clisa": "needs the contrastive pre-training stage and its augmentations from Shen et al. [76]",
}

NON_TORCH_METHODS = ("knn",)


def is_verified(method: str) -> bool:
    if method in ("maet", "maet_at"):
        return True          # ported from the authors' released architecture
    if method in ("knn", "linear"):
        return True          # k=1 nearest neighbour is unambiguous
    return False


def build_model(method: str, hp: Dict[str, float], num_domains: int,
                adversarial: bool = False, prompt: bool = False,
                drop_rate: float = 0.0, drop_path_rate: float = 0.0,
                arch: Optional[Dict[str, object]] = None,
                eeg_dim: int = EEG_DIM, num_classes: int = N_CLASSES) -> nn.Module:
    """``prompt`` creates the per-block emotional prompt parameters that Phase 2
    of the paper's two-phase procedure tunes.

    ``drop_rate`` and ``drop_path_rate`` are the regularization the official
    defaults leave at zero.  Every cross-subject run peaks on inner-validation at
    epoch ~7 of 50 and then gains nothing, which is overfitting to the training
    subjects -- the one thing an unregularized 60k-parameter model on 55k samples
    from 16 people would be expected to do.  Attention dropout is deliberately not
    exposed: it rarely adds beyond these two and would widen the search for little.

    All four extras default to off, so single-phase unregularized runs are
    byte-identical to before.
    """
    if num_classes != N_CLASSES and method not in ("maet", "maet_at", "linear",
                                                   "transformer"):
        raise ValueError(f"{method}: only MAET, the linear probe and the transformer "
                         f"are wired for {num_classes} classes")
    if eeg_dim % V_VIEWS:
        raise ValueError(
            f"eeg_dim={eeg_dim} is not {V_VIEWS} band views: MAET reads the EEG "
            f"as {V_VIEWS} views and a remainder would silently drop or duplicate "
            f"part of one. DE is {EEG_DIM} ({V_VIEWS} x 62); the covariance "
            f"representation is 9765 ({V_VIEWS} x 1953).")
    for name, v in (("drop_rate", drop_rate), ("drop_path_rate", drop_path_rate)):
        if not 0.0 <= v < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {v}")
    if method in _UNIMPLEMENTED:
        raise NotImplementedError(
            f"method {method!r} is not implemented: {_UNIMPLEMENTED[method]}. "
            "Register it in seedvii/models.py::_TORCH_METHODS once you have a "
            "faithful implementation.")
    if method not in _TORCH_METHODS:
        raise KeyError(f"unknown method {method!r}; "
                       f"known: {sorted(_TORCH_METHODS) + list(NON_TORCH_METHODS)}")

    if method in ("linear", "gcnca", "gcnca_bibm", "transformer", "vaswani", "vaswani_at",
                  "rgnn", "rgnn_at", "hcnn", "hcnn_at") and drop_path_rate:
        raise ValueError(
            f"{method} has no stochastic-depth path, so drop_path_rate cannot be "
            f"honoured. Accepting the flag and ignoring it would record a distinct "
            f"job_id while measuring the default -- which is how three earlier bugs "
            f"in this project stayed invisible.")
    arch = dict(ARCH_DEFAULTS, **(arch or {}))
    unknown = set(arch) - set(ARCH_DEFAULTS)
    if unknown:
        raise KeyError(f"unknown arch options {sorted(unknown)}; "
                       f"known: {sorted(ARCH_DEFAULTS)}")
    def _non_default(keys):
        return sorted(k for k in keys if arch[k] != ARCH_DEFAULTS[k])

    if method in ("linear", "gcnca", "gcnca_bibm", "transformer", "vaswani", "vaswani_at",
                  "rgnn", "rgnn_at", "hcnn", "hcnn_at"):
        bad = _non_default(FUSION_ARCH_KEYS)
        if bad:
            raise ValueError(
                f"{method} has no fusion or multimodal readout, so the arch arms "
                f"{bad} cannot be honoured. Same reason as drop_path_rate above: "
                f"accepting the flag and ignoring it records a distinct job_id "
                f"while measuring the default.")
    if method not in ("vaswani", "vaswani_at"):
        if arch["eye_mode"] != ARCH_DEFAULTS["eye_mode"]:
            raise ValueError(f"{method} has no channel-token EEG path for the eye to "
                             f"condition, so eye_mode={arch['eye_mode']!r} cannot be "
                             f"honoured")
        graph_or_grid = ("rgnn", "rgnn_at", "hcnn", "hcnn_at")
        spatial = [k for k in SPATIAL_ARCH_KEYS
                   if not (method in graph_or_grid and k == "montage_path")]
        bad = _non_default(spatial)
        if bad:
            raise ValueError(
                f"{method} has no channel token axis, so the spatial arms {bad} "
                f"cannot be honoured. MAET's embedding collapses all 62 "
                f"electrodes in its first Linear, so there is nothing for a "
                f"scalp-geometry prior to act on -- and silently ignoring the "
                f"flag would record a distinct job_id while measuring the "
                f"default.")

    if method not in TOKENISING_METHODS:
        bad = _non_default(TOKEN_ARCH_KEYS)
        if bad:
            raise ValueError(
                f"{method} has no token sequence, so {bad} cannot be honoured: "
                f"it does not choose an axis to tokenise.")
    if method not in ("hcnn", "hcnn_at"):
        bad = _non_default(HCNN_ARCH_KEYS)
        if bad:
            raise ValueError(
                f"{method} is not HCNN, so {bad} cannot be honoured: nothing "
                f"else here builds a per-band network.")
    if method not in ("rgnn", "rgnn_at"):
        bad = _non_default(RGNN_ARCH_KEYS)
        if bad:
            raise ValueError(
                f"{method} is not RGNN, so {bad} cannot be honoured. The "
                f"adjacency penalty and its distance calibration belong to that "
                f"model; accepting them here would record a distinct job_id "
                f"while measuring the default.")

    attn_bias = None
    if arch["spatial_prior"] is not None:
        if arch["spatial_prior"] != "rgnn":
            raise ValueError(
                f"spatial_prior must be None or 'rgnn', got "
                f"{arch['spatial_prior']!r}")
        if not arch["montage_path"]:
            raise ValueError(
                "spatial_prior='rgnn' needs montage_path pointing at "
                "channel_62_pos.locs; the prior is read from the file rather "
                "than hard-coded so a montage/feature mismatch stays visible.")
        from .montage import attention_bias as _attention_bias
        from .montage import load_locs as _load_locs
        attn_bias = torch.from_numpy(
            _attention_bias(_load_locs(arch["montage_path"]),
                            float(arch["spatial_delta"])))

    rgnn_adj = None
    if method in ("rgnn", "rgnn_at"):
        if not arch["montage_path"]:
            raise ValueError(
                "rgnn needs montage_path pointing at channel_62_pos.locs: its "
                "adjacency is scalp geometry, and reading it from the file "
                "keeps a montage/feature mismatch visible instead of "
                "substituting a random graph.")
        from .montage import load_locs as _load_locs
        from .montage import rgnn_adjacency as _rgnn_adjacency
        rgnn_adj = _rgnn_adjacency(_load_locs(arch["montage_path"]),
                                   float(arch["rgnn_delta"]))

    grid_cells = grid_h = grid_w = None
    if method in ("hcnn", "hcnn_at"):
        if not arch["montage_path"]:
            raise ValueError(
                "hcnn needs montage_path pointing at channel_62_pos.locs: its "
                "input is a picture of the scalp, and reading the placement "
                "from the file keeps a montage/feature mismatch visible.")
        from .montage import load_locs as _load_locs
        from .montage import sparse_grid_positions as _sparse_grid
        grid_cells, grid_h, grid_w = _sparse_grid(_load_locs(arch["montage_path"]))

    reg = {"drop_rate": drop_rate, "drop_path_rate": drop_path_rate}
    model = _TORCH_METHODS[method](hp, num_domains, prompt, reg,
                                   dict(arch, _attn_bias=attn_bias,
                                        _rgnn_adj=rgnn_adj,
                                        _grid_cells=grid_cells,
                                        _grid_h=grid_h, _grid_w=grid_w,
                                        _eeg_dim=eeg_dim,
                                        _num_classes=num_classes))

    if adversarial and not getattr(model, "domain_generalization", False):
        warnings.warn(f"{method}: adversarial training requested but this model has no "
                      "domain classifier; running without it.", RuntimeWarning)
    if not is_verified(method):
        warnings.warn(f"{method}: unverified instantiation -- see the class docstring. "
                      "Results are recorded with verified=false.", RuntimeWarning)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
