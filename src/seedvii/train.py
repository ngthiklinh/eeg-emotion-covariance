"""Leakage-free training loop.

The three leaks in ``1.py`` and what replaces them:

===========================================  ==========================================
``1.py``                                     here
===========================================  ==========================================
``_train_fold`` docstring: "best across the  the grid is never maximised over; every
whole grid, picked by test accuracy"         config is a separate recorded result
early stop on ``_evaluate(model, te_loader)`` early stop on an inner-validation split
36-config grid, ``max`` over test            test tensors are behind ``OneShotTestSet``
===========================================  ==========================================

``OneShotTestSet`` makes the invariant mechanical rather than a matter of
discipline: the trainer is never given the object, and a second read raises.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, replace, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (ALIGN_KINDS, ALIGN_SHRINKAGE,
                     BATCH_SIZE_CROSS, BATCH_SIZE_WITHIN, DISTILL_TEMP,
                     DISTILL_WEIGHT, EYE_DIM, EYE_DIM_GROUPS, EYE_PUPIL_SLICE,
                     GRAD_CLIP, MAX_EPOCHS, N_CLASSES, PATIENCE,
                     SD_ORTH_WEIGHT, SD_PROTO_TEMP, SD_PROTO_WEIGHT,
                     SD_STIM_WEIGHT, TEACHER_MODALITY_DROPOUT, WARMUP_EPOCHS)
from .data import Dataset
from .models import build_model, check_eye_modality, count_params, is_verified
from .splits import Fold
from .version import harness_version


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #

@dataclass
class TrainConfig:
    max_epochs: int = MAX_EPOCHS
    #: Planned horizon used only by schedules that contain t/T.  During a
    #: validation run this is normally identical to ``max_epochs``.  During
    #: final retraining, ``max_epochs`` is the validation-selected stopping
    #: epoch while this remains the original search horizon; otherwise a
    #: checkpoint selected at epoch 5/100 would be retrained under a completely
    #: different 5/5 GRL and label-smoothing trajectory.
    schedule_epochs: Optional[int] = None
    patience: int = PATIENCE
    warmup_epochs: int = WARMUP_EPOCHS
    grad_clip: float = GRAD_CLIP
    #: 'macro_f1' | 'accuracy' select the best checkpoint on inner-validation.
    #: 'final' reports the last epoch and ignores validation entirely -- the paper's
    #: protocol, which holds no subjects back and so has nothing to select on.
    select_metric: str = "macro_f1"
    modality: str = "eeg"                # 'eeg' | 'eye' | 'both'
    #: 1 = train directly on ``modality``.  2 = the paper's procedure: Phase 1 on
    #: EEG+eye jointly, then freeze the backbone and tune only the prompts and the
    #: single-modality head, with ``modality`` as the readout.
    #: Section V-A specifies no schedule at all; 'constant' is the simplest reading.
    lr_schedule: str = "cosine"
    phases: int = 1
    #: Emotional prompt tuning. Section V-A: "Section V-B only", so OFF for the
    #: cross-subject cells. Phase 2 still runs without it -- the stage also trains
    #: "the classifier of a single modality", and head_eeg receives no gradient
    #: from multimodal training, so without the stage EEG-only readout is chance.
    prompt: bool = False
    #: Regularization the official defaults leave at zero. See build_model.
    drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    normalizer: str = "fit_train"        # 'fit_train' | 'per_subject' | 'per_session'
    #: Architecture arms. Defaults preserve the released baseline behaviour;
    #: source and assumptions are recorded explicitly in every result row.
    #: fusion_readout: 'cls' (released implementation -- multimodal reads the 2 cls tokens and
    #:   discards all 10 view tokens) | 'pooled' (reads the same pooled view
    #:   tokens the unimodal paths use).  See models.MAET.forward.
    fusion_readout: str = "cls"
    #: domain_readout: 'cls' (released implementation -- the adversary reads a
    #:   token the EEG-only classifier never sees) | 'pooled' (adversary reads
    #:   what the head reads). The paper does not explicitly specify this readout.
    domain_readout: str = "cls"
    fusion_norm: bool = False           # LayerNorm each branch before the gate
    #: Fusion readout family. 'sum' is the released Eq. (6)-(7).
    fusion_mode: str = "sum"
    #: Keep only windows whose emotional-evocation intensity is >= this. 0
    #: disables. Any positive value drops neutral (its intensity is NaN), so
    #: the task becomes 6-way and chance moves from 14.29% to 16.67%.
    min_intensity: float = 0.0
    #: 'both' filters train, val and test -- the paper's own procedure, and a
    #: different task. 'train' leaves the test set whole, which stays
    #: comparable to every unfiltered number in this project.
    intensity_scope: str = "both"
    #: "<train>:<test>" window selection; config.WINDOW_SELECTS.
    window_select: str = "all:all"
    aux_loss_weight: float = 0.0         # beta on L_eeg + L_eye; 0 disables aux heads
    modality_dropout: float = 0.0        # P(drop EEG) = P(drop eye) = this
    #: Test-time adaptation.  'none' | 'bn' (recompute BatchNorm running stats on
    #: the target subject's own unlabeled features -- see adapt_bn).
    tta: str = "none"
    #: Functional interpretation of the ambiguous paper/repository equations.
    #: 'repo' preserves model.py; 'repo_readme' changes only LayerNorm eps;
    #: 'paper' follows Eq. (1)-(5) and routes unimodal data through Mix-FFN.
    maet_semantics: str = "repo"
    #: Domain-adversarial training has two primary-source implementations:
    #: ``paper_step`` follows Eq. (11)/(13) continuously per optimizer step;
    #: ``readme_epoch`` follows the authors' released README example exactly,
    #: updating alpha and LabelSmoothingCrossEntropy once per epoch.
    domain_training: str = "paper_step"
    #: The paper only says AdamW.  ``split`` is our timm-style grouping that
    #: exempts bias/norm/special tokens; ``all`` is literal
    #: ``AdamW(model.parameters(), weight_decay=...)``.  The authors do not
    #: release optimizer construction, so neither may be silently called exact.
    weight_decay_scope: str = "split"
    #: Unit whose contribution is equalised in the emotion loss.  The release
    #: contains 13--87 windows per subject/clip, so the default ``window`` arm
    #: lets long clips contribute far more gradient than short clips.  The
    #: alternatives are explicit reproduction-ambiguity arms; the paper does
    #: not state that any of them was used.
    loss_weighting: str = "window"       # window | clip | class | clip_class
    #: Input-space augmentation, applied to the TRAINING batch only.  Every
    #: regularizer the harness had before this was parameter-space (dropout,
    #: stochastic depth, weight decay) and all of them moved S3 by +-0.5 pp.
    #: These act on the examples instead, which is the axis the measurements
    #: point at: S1 fits at 99.30 % while S2p reaches 46.54 %, and 20x more
    #: windows (S5 vs S2) buys 0.5 pp -- the model is short of *distinct*
    #: examples, not of samples.
    #: mixup_alpha: Beta(a, a) interpolation of feature pairs and their
    #:   labels.  Directly removes the ability to memorise a single point.
    mixup_alpha: float = 0.0
    #: input_noise: additive Gaussian sigma, in units of the (already
    #:   z-scored) feature scale.
    input_noise: float = 0.0
    #: channel_dropout: P(zero one electrode across ALL 5 bands).  The DE
    #:   vector is band-major, so channel c is indices b*62 + c -- dropping a
    #:   channel means dropping it coherently, which is what a bad electrode
    #:   actually looks like.  EEG only; the 33 eye dims are untouched.
    channel_dropout: float = 0.0
    #: Spatial arms.  Only the channel-token encoder honours these; build_model
    #: refuses them on MAET rather than accepting the flag and ignoring it.
    spatial_prior: Optional[str] = None
    spatial_delta: float = 0.06
    token_axis: str = "channel"
    #: Read from the dataset directory, not hard-coded, so a montage that does
    #: not describe the feature channel axis stays detectable.
    montage_path: Optional[str] = None
    #: RGNN eq. (11) alpha on ||A||_1, and the distance calibration of its
    #: initial adjacency on this montage's coordinates.
    rgnn_l1: float = 0.0
    rgnn_delta: float = 0.06
    #: HCNN: None trains one network on all five bands as input channels;
    #: 1..5 is the paper's separate per-band network.
    hcnn_band: Optional[int] = None
    #: Eye conditioning of the channel-token encoder: 'none' | 'late' | 'gate'.
    eye_mode: str = "none"
    #: In-fold distillation into this (EEG-only) model: 'none' | 'eye' (teacher
    #: MAET + eye + modality dropout) | 'self' (teacher MAET, EEG only -- the
    #: control that separates the eye's contribution from distillation's own).
    distill: str = "none"
    #: Weight each window's distillation term by the teacher's confidence.
    distill_conf: bool = False
    #: SD-MAET: a training-time video branch keeps video identity out of the
    #: emotion branch.
    stim_disentangle: bool = False
    #: 'full' (the first run) | 'detach' (the video branch reads a detached
    #: feature) | 'proto' (no video branch, cross-video prototypes only).
    sd_mode: str = "full"
    #: Label-free subject alignment applied AFTER the normaliser, to the EEG
    #: features only: 'none' | 'coral'. See coral_maps.
    align: str = "none"
    device: str = "cuda"
    amp: bool = False                    # tiny model; AMP usually costs more than it saves
    #: Width of the head, the metrics and the confusion matrix. 7 for SEED-VII;
    #: the runner sets it from the dataset spec (FACED 9).
    n_classes: int = N_CLASSES

    def arch(self, method: Optional[str] = None) -> Dict[str, object]:
        """The subset build_model understands.  aux_heads is derived: the heads
        are only instantiated into the graph when something supervises them.

        ``method`` decides whether the montage path travels: RGNN reads that
        file for its graph without setting ``spatial_prior``, while for every
        other model a stray path trips build_model's spatial guard.
        """
        return {"fusion_readout": self.fusion_readout,
                "fusion_mode": self.fusion_mode,
                "domain_readout": self.domain_readout,
                "fusion_norm": self.fusion_norm,
                "aux_heads": bool(self.aux_loss_weight),
                "semantics": self.maet_semantics,
                "spatial_prior": self.spatial_prior,
                "spatial_delta": self.spatial_delta,
                "token_axis": self.token_axis,
                # Carried only when a prior is actually requested: a stray path
                # would otherwise trip build_model's spatial guard on MAET.
                "montage_path": (self.montage_path
                                 if self.spatial_prior
                                 or method in ("rgnn", "rgnn_at",
                                               "hcnn", "hcnn_at") else None),
                "rgnn_l1": self.rgnn_l1,
                "rgnn_delta": self.rgnn_delta,
                "hcnn_band": self.hcnn_band,
                "eye_mode": self.eye_mode}

    def batch_size(self, cell: str) -> int:
        return BATCH_SIZE_WITHIN if cell in ("S1", "S2", "S2p") else BATCH_SIZE_CROSS


# --------------------------------------------------------------------------- #
#  Test-set guard
# --------------------------------------------------------------------------- #

class OneShotTestSet:
    """Holds the test tensors and yields them exactly once."""

    def __init__(self, tensors: Tuple[torch.Tensor, ...]):
        self._tensors = tensors
        self.reads = 0

    def consume(self) -> Tuple[torch.Tensor, ...]:
        if self.reads:
            raise RuntimeError(
                "test set read twice. The protocol allows exactly one evaluation "
                "after hyper-parameters and the checkpoint are frozen.")
        self.reads += 1
        return self._tensors


# --------------------------------------------------------------------------- #
#  GPU-resident dataset
# --------------------------------------------------------------------------- #


def eye_dim_mask(eye_dims: str = "all") -> np.ndarray:
    """Boolean mask over the 33 eye dimensions for one ablation arm.

    ``nopupil`` is the arm that matters: it removes exactly the 12 PCA-corrected
    pupil dimensions and keeps the 21 kinematic ones, separating a cross-subject
    leak from genuine generalisation of eye behaviour.
    """
    if eye_dims not in EYE_DIM_GROUPS:
        raise ValueError(f"eye_dims must be one of {EYE_DIM_GROUPS}, got {eye_dims!r}")
    mask = np.ones(EYE_DIM, dtype=bool)
    lo, hi = EYE_PUPIL_SLICE
    if eye_dims == "nopupil":
        mask[lo:hi] = False
    elif eye_dims == "pupil":
        mask[:] = False
        mask[lo:hi] = True
    return mask


def fold_norm_stats(gpu, normalizer: str, tr, fold, window_select: str = "all:all"):
    """What ``GpuData.normalised`` needs for this fold: training-window
    statistics for ``fit_train``, training-clip statistics for
    ``per_session_trainclips``, selected-window statistics for
    ``per_session_selected``, nothing for the others."""
    if normalizer == "fit_train":
        return gpu.fit_stats(tr)
    if normalizer == "per_session_trainclips":
        return gpu.session_stats_on_clips(fold.train_clips)
    if normalizer == "per_session_selected":
        train_rule, test_rule = window_select.split(":")
        if window_select == "all:all" or train_rule != test_rule:
            raise ValueError("per_session_selected needs one window rule for "
                             f"training and test, got {window_select!r}")
        return gpu.session_stats_on_mask(
            window_rule_mask(gpu.win_pos, gpu.win_n, train_rule))
    return None


def window_positions(subject, clip_id):
    """Position of each window within its (subject, clip) run, and the run's
    length. Windows of one clip are contiguous and in time order (data.py)."""
    subject, clip_id = np.asarray(subject), np.asarray(clip_id)
    n = len(subject)
    pos = np.zeros(n, dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    start = 0
    for i in range(1, n + 1):
        if i == n or subject[i] != subject[start] or clip_id[i] != clip_id[start]:
            pos[start:i] = np.arange(i - start)
            cnt[start:i] = i - start
            start = i
    return pos, cnt


def window_rule_mask(pos, cnt, rule: str, k: int = 7):
    """Boolean keep-mask for one rule of config.WINDOW_RULES."""
    if rule == "all":
        return torch.ones_like(pos, dtype=torch.bool)
    short = cnt <= k
    if rule == "last7":
        return short | (pos >= cnt - k)
    if rule == "spread7":
        keep = short.clone()
        for n in torch.unique(cnt[~short]).tolist():
            idx = np.unique(np.round(np.linspace(0, n - 1, k)).astype(np.int64))
            m = (cnt == n) & torch.isin(pos, torch.as_tensor(idx, device=pos.device))
            keep |= m
        return keep
    raise ValueError(f"window rule {rule!r}")


def apply_window_select(gpu, cfg, tr, va, te):
    """Training and validation follow the training rule,
    the test split the test rule."""
    if cfg.window_select == "all:all":
        return tr, va, te
    train_rule, test_rule = cfg.window_select.split(":")
    sel = lambda idx, rule: idx[window_rule_mask(gpu.win_pos[idx], gpu.win_n[idx], rule)]
    return sel(tr, train_rule), sel(va, train_rule), sel(te, test_rule)


class GpuData:
    """The whole dataset on device, indexed by slicing.

    SEED-VII is ~90 MB of EEG features plus ~10 MB of eye features, so keeping
    it resident and dropping ``DataLoader`` entirely removes the per-fold
    ``TensorDataset`` rebuild that dominated ``1.py``'s wall clock.
    """

    def __init__(self, ds: Dataset, device: str = "cuda",
                 eye_dims: str = "all", intensity=None):
        self.device = torch.device(device)
        self.X_eeg = torch.from_numpy(ds.X_eeg).to(self.device)
        X_eye = ds.X_eye
        if eye_dims != "all":
            # Zeroed, not dropped: the model keeps its 33-dim input so nothing
            # about the architecture differs between arms of the ablation.
            X_eye = X_eye.copy()
            X_eye[:, ~eye_dim_mask(eye_dims)] = 0.0
        self.eye_dims = eye_dims
        self.X_eye = torch.from_numpy(X_eye).to(self.device)
        self.y = torch.from_numpy(ds.y).to(self.device)
        self.subject = torch.from_numpy(ds.subject).to(self.device)
        self.clip_id = torch.from_numpy(ds.clip_id).to(self.device)
        # Per-window emotional-evocation intensity, or None when the caller did
        # not load it. NaN marks neutral, which has no target emotion to score.
        self.intensity = (None if intensity is None else
                          torch.from_numpy(np.asarray(intensity, dtype=np.float64))
                          .to(self.device))
        self.session = torch.from_numpy(ds.session).to(self.device)
        self.subject_ids = list(ds.subject_ids)
        pos, cnt = window_positions(ds.subject, ds.clip_id)
        self.win_pos = torch.from_numpy(pos).to(self.device)
        self.win_n = torch.from_numpy(cnt).to(self.device)

        # Per-subject statistics for the `per_subject` normaliser.  These use no
        # labels, only each subject's own feature distribution, so they are
        # transductive but legitimate -- and the spec requires reporting both
        # variants separately because the paper never says which it used.
        self._per_subject_stats: Dict[int, Tuple[torch.Tensor, ...]] = {}
        for s in self.subject_ids:
            m = self.subject == s
            self._per_subject_stats[s] = (
                self.X_eeg[m].mean(0), self.X_eeg[m].std(0).clamp_min(1e-6),
                self.X_eye[m].mean(0), self.X_eye[m].std(0).clamp_min(1e-6),
            )

        # Per-(subject, session) statistics.  Same label-free argument as above,
        # but the unit is one recording day rather than one person, which is the
        # unit the drift actually lives on.  Sessions with too few samples to
        # estimate a std are left out and fall back to the subject's own stats.
        self._per_session_stats: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}
        for s in self.subject_ids:
            sub_m = self.subject == s
            for k in torch.unique(self.session[sub_m]).tolist():
                m = sub_m & (self.session == k)
                if int(m.sum()) < 2:
                    continue
                self._per_session_stats[(s, int(k))] = (
                    self.X_eeg[m].mean(0), self.X_eeg[m].std(0).clamp_min(1e-6),
                    self.X_eye[m].mean(0), self.X_eye[m].std(0).clamp_min(1e-6),
                )

    def session_stats_on_clips(self, clips) -> Tuple[Dict, Dict]:
        """Per-subject and per-(subject, session) statistics over the windows
        of ``clips`` only. Same fallback rule as
        ``per_session``: a session with fewer than two such windows uses the
        subject's statistics."""
        keep = torch.isin(self.clip_id,
                          torch.as_tensor(sorted(int(c) for c in clips),
                                          device=self.clip_id.device))
        return self.session_stats_on_mask(keep)

    def session_stats_on_mask(self, keep: torch.Tensor) -> Tuple[Dict, Dict]:
        """The same statistics over the windows where ``keep`` is true, for
        every subject (the windows a window rule selects)."""
        subj, sess = {}, {}
        for s in self.subject_ids:
            sub_m = (self.subject == s) & keep
            if int(sub_m.sum()) < 2:
                continue
            subj[s] = (self.X_eeg[sub_m].mean(0), self.X_eeg[sub_m].std(0).clamp_min(1e-6),
                       self.X_eye[sub_m].mean(0), self.X_eye[sub_m].std(0).clamp_min(1e-6))
            for k in torch.unique(self.session[sub_m]).tolist():
                m = sub_m & (self.session == k)
                if int(m.sum()) < 2:
                    continue
                sess[(s, int(k))] = (
                    self.X_eeg[m].mean(0), self.X_eeg[m].std(0).clamp_min(1e-6),
                    self.X_eye[m].mean(0), self.X_eye[m].std(0).clamp_min(1e-6))
        return subj, sess

    def normalised(self, idx: torch.Tensor, normalizer: str,
                   fit_stats: Optional[Tuple[torch.Tensor, ...]] = None
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        xe, xy = self.X_eeg[idx], self.X_eye[idx]
        if normalizer == "fit_train":
            me, se, my, sy = fit_stats
            return (xe - me) / se, (xy - my) / sy
        if normalizer == "per_subject":
            subs = self.subject[idx]
            out_e, out_y = torch.empty_like(xe), torch.empty_like(xy)
            for s in self.subject_ids:
                m = subs == s
                if not bool(m.any()):
                    continue
                me, se, my, sy = self._per_subject_stats[s]
                out_e[m] = (xe[m] - me) / se
                out_y[m] = (xy[m] - my) / sy
            return out_e, out_y
        if normalizer in ("per_session", "per_session_trainclips",
                          "per_session_selected"):
            if normalizer == "per_session":
                subj_stats, sess_stats = self._per_subject_stats, self._per_session_stats
            else:
                if fit_stats is None:
                    raise ValueError(f"{normalizer} needs the fold's "
                                     "statistics (session_stats_on_clips)")
                subj_stats, sess_stats = fit_stats
            subs, sess = self.subject[idx], self.session[idx]
            out_e, out_y = torch.empty_like(xe), torch.empty_like(xy)
            # Start from the subject-level normalisation so a session that was
            # too short to get its own statistics is still normalised, rather
            # than silently left on the raw scale.
            for s in self.subject_ids:
                m = subs == s
                if not bool(m.any()):
                    continue
                if s not in subj_stats:
                    raise ValueError(f"no training-clip windows for subject {s}")
                me, se, my, sy = subj_stats[s]
                out_e[m] = (xe[m] - me) / se
                out_y[m] = (xy[m] - my) / sy
            for (s, k), (me, se, my, sy) in sess_stats.items():
                m = (subs == s) & (sess == k)
                if not bool(m.any()):
                    continue
                out_e[m] = (xe[m] - me) / se
                out_y[m] = (xy[m] - my) / sy
            return out_e, out_y
        raise ValueError(f"unknown normalizer {normalizer!r}")

    def fit_stats(self, train_idx: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        xe, xy = self.X_eeg[train_idx], self.X_eye[train_idx]
        return (xe.mean(0), xe.std(0).clamp_min(1e-6),
                xy.mean(0), xy.std(0).clamp_min(1e-6))


# --------------------------------------------------------------------------- #
#  Schedules
# --------------------------------------------------------------------------- #

def check_align(align: str, normalizer: str) -> None:
    """Refuse the combinations whose number would not mean what it says."""
    if align not in ALIGN_KINDS:
        raise ValueError(f"--align {align!r}: choose from {', '.join(ALIGN_KINDS)}")
    if align == "coral" and normalizer not in ("per_subject", "per_session"):
        raise ValueError("--align coral needs --normalizers per_subject or per_session: "
                         "it whitens each group around ITS OWN centre, and fit_train "
                         "centres every group on one shared mean, so a group's "
                         "covariance would carry its mean offset instead")


def _shrunk_cov(x: torch.Tensor, shrinkage: float) -> torch.Tensor:
    xc = (x - x.mean(0, keepdim=True)).double()
    c = (xc.T @ xc) / max(1, xc.shape[0] - 1)
    d = c.shape[0]
    eye = torch.eye(d, dtype=c.dtype, device=c.device)
    return (1.0 - shrinkage) * c + shrinkage * torch.diagonal(c).mean() * eye


def _sym_power(c: torch.Tensor, power: float, eps: float = 1e-8) -> torch.Tensor:
    w, v = torch.linalg.eigh(c)
    return (v * w.clamp_min(eps).pow(power)) @ v.T


def coral_maps(gpu, normalizer: str, train_idx: torch.Tensor,
               shrinkage: float = ALIGN_SHRINKAGE,
               stats=None) -> Dict[Tuple[int, int], torch.Tensor]:
    """One linear map per (subject, session): whiten by its own covariance, then
    recolour with the fold's training pool.

    Per-session z-scoring already matches each recording day's mean and its
    per-dimension spread. What it cannot touch is the CORRELATION between the
    310 dimensions, which differs between people for reasons that have nothing
    to do with emotion -- cap placement, head geometry, impedance. CORAL matches
    that too: ``x C_group^{-1/2} C_train^{1/2}``.

    Labels are never read; only feature distributions, the same thing
    ``per_session`` already reads from the test subject. The TEST group's own
    windows are part of its covariance, so this is transductive in exactly the
    way the chosen normaliser already is -- and no further.
    """
    xe_tr, _ = gpu.normalised(train_idx, normalizer, stats)
    target = _sym_power(_shrunk_cov(xe_tr, shrinkage), 0.5)
    subs, sess = gpu.subject, gpu.session
    maps: Dict[Tuple[int, int], torch.Tensor] = {}
    for s in gpu.subject_ids:
        sub_m = subs == s
        for k in torch.unique(sess[sub_m]).tolist():
            idx = torch.nonzero(sub_m & (sess == k), as_tuple=False).flatten()
            xg, _ = gpu.normalised(idx, normalizer, stats)
            maps[(int(s), int(k))] = (
                _sym_power(_shrunk_cov(xg, shrinkage), -0.5) @ target).float()
    return maps


def apply_coral(gpu, idx: torch.Tensor, x: torch.Tensor,
                maps: Dict[Tuple[int, int], torch.Tensor]) -> torch.Tensor:
    """Apply each group's map to its own rows.  Rows of a group with no map --
    which cannot happen for data coral_maps has seen -- are left untouched."""
    subs, sess = gpu.subject[idx], gpu.session[idx]
    out = x.clone()
    for (s, k), m_ in maps.items():
        m = (subs == s) & (sess == k)
        if bool(m.any()):
            out[m] = x[m] @ m_.to(x.dtype)
    return out


def dann_lambda(step: int, total: int) -> float:
    """lambda = 2 / (1 + exp(-10 p)) - 1, p = t / T   (paper, eq. below (13))."""
    p = min(1.0, step / max(1, total))
    return 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0


def els_gamma(step: int, total: int, k: int) -> float:
    """gamma = 1 - ((K-1)/K) (t/T)   (paper, below eq. (11)).

    Anneals from 1 (hard domain label) to 1/K (uniform), i.e. smoothing
    *increases* over training, which is what "gradually decreases gamma" means.
    """
    p = min(1.0, step / max(1, total))
    return 1.0 - (k - 1) / k * p


LR_SCHEDULES = ("cosine", "constant")
DOMAIN_TRAINING_MODES = ("paper_step", "readme_epoch")
WEIGHT_DECAY_SCOPES = ("split", "all")
LOSS_WEIGHTING_MODES = ("window", "clip", "class", "clip_class")


def sample_loss_weights(y: torch.Tensor, subject: torch.Tensor,
                        clip_id: torch.Tensor, mode: str) -> Optional[torch.Tensor]:
    """Return per-window weights for one training fold.

    ``clip`` gives every (subject, clip) unit equal total weight. ``class``
    gives every emotion equal total weight. ``clip_class`` first equalises
    clips within each emotion and then equalises the seven emotions.  The
    returned vector has mean one; :func:`weighted_cross_entropy` still divides
    by the weight sum of each mini-batch so gradient scale does not depend on
    which weighted samples happen to share a batch.

    ``window`` deliberately returns ``None`` so the historical code path keeps
    using PyTorch's ordinary mean cross-entropy byte-for-byte.
    """
    if mode not in LOSS_WEIGHTING_MODES:
        raise ValueError(
            f"loss_weighting must be one of {LOSS_WEIGHTING_MODES}, got {mode!r}")
    if mode == "window":
        return None
    if not (y.ndim == subject.ndim == clip_id.ndim == 1):
        raise ValueError("y, subject and clip_id must be one-dimensional")
    if not (y.numel() == subject.numel() == clip_id.numel()) or y.numel() == 0:
        raise ValueError("y, subject and clip_id must be non-empty and aligned")

    if bool((y < 0).any()):
        raise ValueError("emotion labels must be non-negative")
    weights = torch.ones(y.numel(), device=y.device, dtype=torch.float32)
    if mode == "class":
        class_counts = torch.bincount(y.to(torch.long))
        weights = 1.0 / class_counts[y.to(torch.long)].to(torch.float32)
    else:
        # A subject/clip pair is globally unique even though clip IDs repeat
        # across subjects.  Encoding the pair prevents those repeats from being
        # collapsed into one group.
        clip_span = int(clip_id.max().item()) + 1
        pair = subject.to(torch.long) * clip_span + clip_id.to(torch.long)
        unique_pairs, inverse, pair_counts = torch.unique(
            pair, return_inverse=True, return_counts=True)
        n_classes = int(y.max().item()) + 1
        presence = torch.zeros(
            unique_pairs.numel(), n_classes, device=y.device, dtype=torch.float32)
        presence.index_add_(
            0, inverse, F.one_hot(y.to(torch.long), num_classes=n_classes).to(torch.float32))
        if bool(((presence > 0).sum(1) != 1).any()):
            raise ValueError("one subject/clip group contains multiple emotion labels")
        pair_class = presence.argmax(1)
        scale = pair_counts[inverse].to(torch.float32)
        if mode == "clip_class":
            groups_per_class = torch.bincount(pair_class, minlength=n_classes)
            scale = scale * groups_per_class[pair_class[inverse]].to(torch.float32)
        weights = 1.0 / scale

    return weights / weights.mean().clamp_min(1e-12)


def weighted_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                           weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Ordinary CE for the historical arm, weighted CE for explicit arms."""
    if weight is None:
        return F.cross_entropy(logits, target)
    if weight.ndim != 1 or weight.numel() != target.numel():
        raise ValueError("weight must be a vector aligned with target")
    losses = F.cross_entropy(logits, target, reduction="none")
    return (losses * weight).sum() / weight.sum().clamp_min(1e-12)


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      temperature: float, confidence: bool = False) -> torch.Tensor:
    """T^2 * KL(teacher_T || student_T), per window, averaged.

    ``confidence`` weights each window by the teacher's certainty,
    w = 1 - H(softmax(z_teacher)) / log C, and normalises by the total weight:
    without the normalisation the weighting would also shrink the whole term,
    and the confidence arm would differ from the plain one in two ways.
    """
    t = float(temperature)
    p_t = F.softmax(teacher_logits / t, dim=1)
    log_q = F.log_softmax(student_logits / t, dim=1)
    kl = (p_t * (torch.log(p_t.clamp_min(1e-12)) - log_q)).sum(1)
    if not confidence:
        return t * t * kl.mean()
    p1 = F.softmax(teacher_logits, dim=1)
    ent = -(p1 * torch.log(p1.clamp_min(1e-12))).sum(1)
    w = (1.0 - ent / math.log(teacher_logits.size(1))).clamp_min(0.0)
    total = w.sum()
    if float(total) <= 1e-12:
        return (student_logits * 0.0).sum()
    return t * t * (w * kl).sum() / total


DISTILL_KINDS = ("none", "eye", "self")


def check_distill(method, modality, distill, distill_conf=False, phases=1,
                  mixup_alpha=0.0, modality_dropout=0.0) -> None:
    """Refuse every distillation combination that would record one thing and
    measure another -- before any GPU time is spent."""
    if distill not in DISTILL_KINDS:
        raise ValueError(f"--distill {distill!r}: choose from {', '.join(DISTILL_KINDS)}")
    if distill == "none":
        if distill_conf:
            raise ValueError("--distill-conf weights the distillation term, and "
                             "--distill none has none")
        return
    if method != "maet":
        raise ValueError(f"--distill with {method}: this round distils into MAET only")
    if modality != "eeg":
        raise ValueError(f"--distill needs --modality eeg: the student is the EEG-only "
                         f"model scored at test (got --modality {modality})")
    if phases != 1:
        raise ValueError("--distill with --phases 2: the two-phase arm is its own "
                         "comparison and does not combine with a teacher")
    if mixup_alpha:
        raise ValueError("--distill with mixup: a mixed batch no longer lines up with "
                         "the teacher's per-window logits")
    if modality_dropout:
        raise ValueError("--distill with --modality-dropout: the student is EEG-only "
                         "and has no second modality to drop")


def clip_prototypes(z: torch.Tensor, clip_idx: torch.Tensor, n_clips: int) -> torch.Tensor:
    """Mean embedding of each training video, over every window of it."""
    P = torch.zeros(n_clips, z.size(1), device=z.device, dtype=z.dtype).index_add_(0, clip_idx, z)
    cnt = torch.bincount(clip_idx, minlength=n_clips).clamp_min(1).to(z.dtype).unsqueeze(1)
    return P / cnt


def emotion_prototypes(P: torch.Tensor, clip_label: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Unit-norm mean of the video prototypes of each emotion -- one vote per
    video, so a long clip does not outweigh a short one."""
    S = torch.zeros(n_classes, P.size(1), device=P.device, dtype=P.dtype).index_add_(0, clip_label, P)
    cnt = torch.bincount(clip_label, minlength=n_classes).clamp_min(1).to(P.dtype).unsqueeze(1)
    return F.normalize(S / cnt, dim=1)


def prototype_loss(z, clip_idx, y, P, clip_label, n_classes, tau, exclude_own=True):
    """Cross-entropy over cosine similarity to the emotion prototypes.

    With ``exclude_own`` the true emotion's prototype is rebuilt without the
    window's own video: the window has to resemble its emotion as it shows in
    OTHER videos, so recognising the video itself earns nothing.
    """
    z = F.normalize(z, dim=1)
    S = torch.zeros(n_classes, P.size(1), device=P.device, dtype=P.dtype).index_add_(0, clip_label, P)
    cnt = torch.bincount(clip_label, minlength=n_classes).to(P.dtype)
    Q = F.normalize(S / cnt.clamp_min(1).unsqueeze(1), dim=1)
    logits = z @ Q.T / tau
    if exclude_own:
        others = (cnt[y] - 1).clamp_min(1).unsqueeze(1)
        own_out = F.normalize((S[y] - P[clip_idx]) / others, dim=1)
        logits = logits.scatter(1, y.unsqueeze(1), ((z * own_out).sum(1) / tau).unsqueeze(1))
    return F.cross_entropy(logits, y)


def cross_correlation_loss(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean squared cross-correlation between two branches over the batch.

    Zero when no dimension of one branch linearly tracks any dimension of the
    other. Per-window cosine would only make the two vectors of each window
    perpendicular, which leaves the information free to be shared."""
    a = (a - a.mean(0)) / (a.std(0, unbiased=False) + eps)
    b = (b - b.mean(0)) / (b.std(0, unbiased=False) + eps)
    return ((a.T @ b / a.size(0)) ** 2).mean()


SD_MODES = ("full", "detach", "proto")


def check_sd(method, modality, sd, phases=1, mixup_alpha=0.0, distill="none",
             modality_dropout=0.0, sd_mode="full") -> None:
    """Refuse every SD-MAET combination that would record one thing and measure
    another -- before any GPU time is spent."""
    if sd_mode not in SD_MODES:
        raise ValueError(f"--sd-mode {sd_mode!r}: choose from {', '.join(SD_MODES)}")
    if not sd:
        if sd_mode != "full":
            raise ValueError("--sd-mode only applies with --stim-disentangle")
        return
    if method != "maet":
        raise ValueError(f"--stim-disentangle with {method}: SD-MAET is built on MAET only")
    if modality != "eeg":
        raise ValueError(f"--stim-disentangle needs --modality eeg: the emotion branch is "
                         f"the EEG-only readout (got --modality {modality})")
    if phases != 1:
        raise ValueError("--stim-disentangle with --phases 2: the two-phase arm is its "
                         "own comparison")
    if mixup_alpha:
        raise ValueError("--stim-disentangle with mixup: a mixed window has no single video")
    if distill != "none":
        raise ValueError("--stim-disentangle with --distill: one intervention per arm")
    if modality_dropout:
        raise ValueError("--stim-disentangle with --modality-dropout: the model is "
                         "EEG-only and has no second modality to drop")


def _sd_train_clips(gpu, tr):
    """Index the fold's training videos 0..K-1 and give each its emotion.

    Only training rows are read, so at S3'/S4 the held-out videos never get a
    class in the video head."""
    clips = gpu.clip_id[tr]
    uniq = torch.unique(clips)
    idx = torch.searchsorted(uniq, clips)
    label = torch.zeros(uniq.numel(), dtype=torch.long, device=clips.device).scatter_(
        0, idx, gpu.y[tr])
    if int(torch.bincount(label, minlength=N_CLASSES).min()) < 2:
        raise ValueError("SD-MAET needs at least two training videos per emotion: "
                         "the cross-video prototype leaves the window's own video out")
    return idx, label


@torch.no_grad()
def _sd_embeddings(model, xe, batch):
    model.eval()
    ze, zs = [], []
    for i in range(0, xe.size(0), batch):
        _forward(model, xe[i:i + batch], None, "eeg", 0.0)
        ze.append(model.last_ze)
        zs.append(model.last_zs)
    return torch.cat(ze), torch.cat(zs)


def _sd_clip_protos(model, xe, clip, n_clips, batch):
    """One no-grad pass in eval mode -- no dropout, so no random number drawn."""
    ze, _ = _sd_embeddings(model, xe, batch)
    return clip_prototypes(F.normalize(ze, dim=1), clip, n_clips)


def _sd_diagnostics(model, xe, clip, clip_label, batch):
    """clip_spread: mean cosine distance of each video prototype from its
    emotion prototype -- how video-specific the emotion branch still is.
    clip_head_acc: whether the video branch learned the videos at all."""
    ze, zs = _sd_embeddings(model, xe, batch)
    P = clip_prototypes(F.normalize(ze, dim=1), clip, int(clip_label.numel()))
    Q = emotion_prototypes(P, clip_label, N_CLASSES)
    spread = float((1.0 - (F.normalize(P, dim=1) * Q[clip_label]).sum(1)).mean())
    acc = float((model.head_clip(zs).argmax(1) == clip).float().mean())
    return {"clip_spread": spread, "clip_head_acc": acc}


def lr_multiplier(epoch: int, lr_schedule: str, warmup: int, total: int) -> float:
    """Learning-rate multiplier for one epoch.

    Section V-A specifies AdamW and a set of rates, and says nothing about a
    schedule -- so ``constant`` is the simplest faithful reading and ``cosine`` is
    an addition of ours.  That addition is not a detail: correcting its horizon was
    worth +6.3 pp, more than any other single change measured.

    ``warmup=0`` is supported; the previous helper divided by zero there.
    """
    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {lr_schedule!r}")
    if warmup > 0 and epoch < warmup:
        return (epoch + 1) / warmup
    if lr_schedule == "constant":
        return 1.0
    prog = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def cosine_warmup(epoch: int, warmup: int, total: int) -> float:
    if epoch < warmup:
        return (epoch + 1) / warmup
    prog = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def domain_alpha(mode: str, *, step: int, total_steps: int,
                 epoch: int, total_epochs: int) -> float:
    """GRL coefficient under the two published descriptions.

    The paper writes ``t/T`` in optimizer steps.  The repository README code
    instead computes the same logistic expression from ``epoch / epochs`` and
    holds it constant throughout that epoch.
    """
    if mode == "paper_step":
        return dann_lambda(step, total_steps)
    if mode == "readme_epoch":
        p = epoch / max(1, total_epochs)
        return 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
    raise ValueError(
        f"domain_training must be one of {DOMAIN_TRAINING_MODES}, got {mode!r}")


def domain_classification_loss(logits: torch.Tensor, target: torch.Tensor, *,
                               mode: str, step: int, total_steps: int,
                               epoch: int, total_epochs: int,
                               n_domains: int) -> torch.Tensor:
    """Domain loss under the paper equation or the official README snippet.

    ``readme_epoch`` deliberately implements the README's generic label-
    smoothing loss, including its ``epsilon=(K-1)/K*epoch/epochs`` assignment.
    That is not algebraically identical to Eq. (11), so it is a separate arm.
    """
    logp = F.log_softmax(logits, dim=1)
    if mode == "paper_step":
        gamma = els_gamma(step, total_steps, n_domains)
        soft = torch.full(
            (target.numel(), n_domains),
            (1.0 - gamma) / (n_domains - 1),
            device=logits.device,
            dtype=logits.dtype,
        )
        soft.scatter_(1, target.view(-1, 1), gamma)
        return -(soft * logp).sum(1).mean()
    if mode == "readme_epoch":
        epsilon = (n_domains - 1) / n_domains * epoch / max(1, total_epochs)
        uniform_ce = -logp.mean(dim=1).mean()
        nll = F.nll_loss(logp, target)
        return epsilon * uniform_ce + (1.0 - epsilon) * nll
    raise ValueError(
        f"domain_training must be one of {DOMAIN_TRAINING_MODES}, got {mode!r}")


def make_optimizer(model: nn.Module, hp: Dict[str, float], scope: str
                   ) -> torch.optim.Optimizer:
    """Construct AdamW while keeping the unpublished decay convention explicit."""
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if scope == "all":
        return torch.optim.AdamW(
            [p for _, p in params], lr=hp["lr"], weight_decay=hp["weight_decay"])
    if scope == "split":
        decay, no_decay = [], []
        skip = getattr(model, "no_weight_decay", lambda: set())()
        for name, p in params:
            (no_decay if (name in skip or p.ndim <= 1) else decay).append(p)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": hp["weight_decay"]},
             {"params": no_decay, "weight_decay": 0.0}], lr=hp["lr"])
    raise ValueError(
        f"weight_decay_scope must be one of {WEIGHT_DECAY_SCOPES}, got {scope!r}")


# --------------------------------------------------------------------------- #
#  Metrics
# --------------------------------------------------------------------------- #

def _metrics(pred: torch.Tensor, true: torch.Tensor,
             n_classes: int = N_CLASSES) -> Dict[str, float]:
    acc = (pred == true).float().mean().item()
    f1s = []
    for c in range(n_classes):
        tp = ((pred == c) & (true == c)).sum().item()
        fp = ((pred == c) & (true != c)).sum().item()
        fn = ((pred != c) & (true == c)).sum().item()
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s))}


def confusion(pred: torch.Tensor, true: torch.Tensor,
              n_classes: int = N_CLASSES) -> List[List[int]]:
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long, device=pred.device)
    for t, p in zip(true.view(-1), pred.view(-1)):
        cm[t, p] += 1
    return cm.cpu().tolist()


# --------------------------------------------------------------------------- #
#  Core
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _forward(model, xe, xy, modality: str, alpha: float):
    """Always returns ``(logits, domain_logits, aux)``.

    MAET returns the 3-tuple; the two baselines still return 2.  Normalising
    here keeps every call site on one contract.
    """
    if modality == "eeg":
        out = model(eeg=xe, eye=None, alpha=alpha)
    elif modality == "eye":
        out = model(eeg=None, eye=xy, alpha=alpha)
    else:
        out = model(eeg=xe, eye=xy, alpha=alpha)
    return out if len(out) == 3 else (out[0], out[1], None)


@torch.no_grad()
def _predict_logits(model, xe, xy, modality: str, batch: int,
                    gates: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, xe.size(0), batch):
        logits, _, _ = _forward(model, xe[i:i + batch], xy[i:i + batch], modality, 0.0)
        out.append(logits)
        # Read-only: the gate this very forward already computed. Nothing is
        # recomputed and no random number is drawn, so the logits are identical
        # whether or not anyone collects the gates.
        if gates is not None and getattr(model, "last_gate", None) is not None:
            gates.append(model.last_gate)
    return torch.cat(out)


@torch.no_grad()
def _predict(model, xe, xy, modality: str, batch: int) -> torch.Tensor:
    return _predict_logits(model, xe, xy, modality, batch).argmax(1)


def adapt_bn(model: nn.Module, xe: torch.Tensor, xy: torch.Tensor,
             modality: str, batch: int) -> int:
    """Recompute BatchNorm running statistics on the target subject's own data.

    Label-free: only the features are read, never ``y``.  It runs *after*
    ``OneShotTestSet.consume()``, on the tensors that call already returned, so
    the one-read guarantee is untouched -- there is no second read of the test
    set, and nothing is selected on it.

    Transductive: it needs a batch of the new subject's EEG, not a single
    sample.  That is the same argument that already licenses ``per_subject``,
    and it fits the deployment story -- a new person's EEG can be collected with
    no stimulus and no labels, the statistics adapt, then you predict.

    ``momentum=None`` makes BatchNorm accumulate a cumulative moving average, so
    the resulting statistics are the exact mean/var over the passed data rather
    than an EMA whose value depends on batch order.  Only the BN modules are put
    in train mode, so dropout and stochastic depth stay off.

    Returns the number of BatchNorm layers **actually** re-estimated.  MAET has
    two -- one per modality branch -- and a unimodal pass only exercises one of
    them, so returning ``len(bns)`` would record an adaptation that never
    happened.  A layer the forward pass never reached keeps its trained
    statistics rather than the reset ones: wiping a branch to (0, 1) and leaving
    it there would silently corrupt any readout that later used it.
    """
    model.eval()
    bns = [m for m in model.modules()
           if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bns:
        return 0

    saved = [(m.running_mean.clone() if m.running_mean is not None else None,
              m.running_var.clone() if m.running_var is not None else None,
              m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None,
              m.momentum) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None        # cumulative average: order-independent
        m.train()

    with torch.no_grad():
        for i in range(0, xe.size(0), batch):
            if xe[i:i + batch].size(0) < 2:      # BatchNorm needs >1 sample
                continue
            _forward(model, xe[i:i + batch], xy[i:i + batch], modality, 0.0)

    adapted = 0
    for m, (mean, var, nbt, mom) in zip(bns, saved):
        m.eval()
        m.momentum = mom                          # restore; do not leak None
        if m.num_batches_tracked is not None and int(m.num_batches_tracked) > 0:
            adapted += 1
        else:                                     # never reached: undo the reset
            if mean is not None:
                m.running_mean.copy_(mean)
            if var is not None:
                m.running_var.copy_(var)
            if nbt is not None:
                m.num_batches_tracked.copy_(nbt)
    return adapted


N_BANDS, N_CHANNELS = 5, 62


def augment_eeg(xe: torch.Tensor, noise: float, chan_drop: float) -> torch.Tensor:
    """Input-space augmentation of a training batch of 310-d DE vectors.

    Returns ``xe`` unchanged when both knobs are zero, so a default run is
    bit-identical to before.
    """
    if noise <= 0.0 and chan_drop <= 0.0:
        return xe
    out = xe
    if noise > 0.0:
        out = out + noise * torch.randn_like(out)
    if chan_drop > 0.0:
        # (B, bands, channels) view of the band-major layout, so a dropped
        # channel is removed from every band at once.
        B = out.size(0)
        keep = (torch.rand(B, 1, N_CHANNELS, device=out.device) >= chan_drop)
        out = (out.view(B, N_BANDS, N_CHANNELS) * keep).reshape(B, -1)
    return out


def mixup_batch(xe: torch.Tensor, xy: torch.Tensor, alpha: float):
    """Beta(alpha, alpha) interpolation of a batch with a shuffled copy.

    Returns ``(xe, xy, perm, lam)``.  The loss is then the lam-weighted sum of
    the two label targets -- standard mixup, applied here to features rather
    than images.  ``lam`` is a single scalar per batch, not per sample, which
    keeps the two-term loss exact.
    """
    if alpha <= 0.0:
        return xe, xy, None, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(xe.size(0), device=xe.device)
    return (lam * xe + (1.0 - lam) * xe[perm],
            lam * xy + (1.0 - lam) * xy[perm], perm, lam)


def train_model(model: nn.Module, data: Dict[str, torch.Tensor], cfg: TrainConfig,
                hp: Dict[str, float], batch: int, adversarial: bool,
                n_domains: int, frozen_backbone: bool = False) -> Dict[str, object]:
    """Fit on ``train``, select the checkpoint on ``val``.  Test is not visible here."""
    dev = torch.device(cfg.device)
    xe_tr, xy_tr, y_tr = data["train"]
    xe_va, xy_va, y_va = data["val"]
    dom_tr = data.get("domain")
    train_weight = data.get("train_weight")
    teacher_logits = data.get("teacher_logits")
    sd_clip = data.get("clip")
    sd_clip_label = data.get("clip_label")
    sd_protos = None

    opt = make_optimizer(model, hp, cfg.weight_decay_scope)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: lr_multiplier(e, cfg.lr_schedule, cfg.warmup_epochs,
                                     cfg.max_epochs))
    n = xe_tr.size(0)
    if train_weight is not None and train_weight.numel() != n:
        raise ValueError("train_weight is not aligned with the training tensors")
    # ceil: the loop below runs ceil(n/batch) steps, so a floor here let the
    # lambda ramp and gamma anneal finish an epoch early.
    steps_per_epoch = max(1, -(-n // batch))
    schedule_epochs = cfg.schedule_epochs or cfg.max_epochs
    if schedule_epochs < cfg.max_epochs:
        raise ValueError(
            "schedule_epochs cannot be shorter than max_epochs: the schedule "
            "would reach/exceed its declared horizon before training ends")
    total_steps = steps_per_epoch * schedule_epochs
    step = 0

    best = {"score": -1.0, "epoch": -1, "state": None}
    stale = 0
    history: List[float] = []

    for epoch in range(cfg.max_epochs):
        # SD-MAET: rebuild the video prototypes from the current model, from the
        # second epoch on (a random model's prototypes would be random too).
        if sd_clip is not None and epoch >= 1:
            sd_protos = _sd_clip_protos(model, xe_tr, sd_clip,
                                        int(sd_clip_label.numel()), batch)
        # A linear probe on a frozen backbone must run that backbone in eval mode:
        # requires_grad=False stops gradients but not BatchNorm running statistics,
        # so train() would let the frozen normalization drift through Phase 2.
        model.eval() if frozen_backbone else model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if idx.numel() < 2:            # BatchNorm needs >1 sample
                continue
            alpha = (domain_alpha(
                cfg.domain_training, step=step, total_steps=total_steps,
                epoch=epoch, total_epochs=schedule_epochs) if adversarial else 0.0)
            # Modality dropout (arm A3).  Per batch, not per sample: the forward
            # branches on `eeg is None` for the whole batch, and a per-sample
            # variant would need masking inside every block for no extra signal.
            # Both modalities are never dropped at once.
            step_modality = cfg.modality
            if cfg.modality_dropout and cfg.modality == "both":
                r = random.random()
                if r < cfg.modality_dropout:
                    step_modality = "eye"          # EEG dropped
                elif r < 2 * cfg.modality_dropout:
                    step_modality = "eeg"          # eye dropped
            xe_b = augment_eeg(xe_tr[idx], cfg.input_noise, cfg.channel_dropout)
            xy_b = xy_tr[idx]
            xe_b, xy_b, mix_perm, lam = mixup_batch(xe_b, xy_b, cfg.mixup_alpha)

            logits, dom_logits, aux = _forward(
                model, xe_b, xy_b, step_modality, alpha)
            batch_weight = train_weight[idx] if train_weight is not None else None
            loss = weighted_cross_entropy(logits, y_tr[idx], batch_weight)
            if mix_perm is not None:
                # Mixed input carries both labels; weight them by lam.
                loss = lam * loss + (1.0 - lam) * weighted_cross_entropy(
                    logits, y_tr[idx][mix_perm], batch_weight)

            # In-fold distillation: the teacher's per-window distribution on the
            # same training windows. check_distill refuses mixup, so idx lines up.
            if teacher_logits is not None and DISTILL_WEIGHT:
                loss = loss + DISTILL_WEIGHT * distillation_loss(
                    logits, teacher_logits[idx], DISTILL_TEMP, cfg.distill_conf)

            # SD-MAET: the video branch learns the videos, the two branches are
            # kept uncorrelated, and the emotion branch is pulled toward each
            # emotion as it shows in the OTHER videos.
            if sd_clip is not None:
                ze, zs = model.last_ze, model.last_zs
                if cfg.sd_mode != "proto":
                    loss = loss + SD_STIM_WEIGHT * F.cross_entropy(model.head_clip(zs), sd_clip[idx])
                    # detach: the orthogonality term moves only the emotion branch.
                    loss = loss + SD_ORTH_WEIGHT * cross_correlation_loss(
                        ze, zs.detach() if cfg.sd_mode == "detach" else zs)
                if sd_protos is not None:
                    loss = loss + SD_PROTO_WEIGHT * prototype_loss(
                        ze, sd_clip[idx], y_tr[idx], sd_protos, sd_clip_label,
                        N_CLASSES, SD_PROTO_TEMP)

            # Auxiliary unimodal supervision (arm A2).  Only present when both
            # modalities went through this step; a modality-dropped step already
            # trains its branch directly.
            if aux is not None and cfg.aux_loss_weight:
                loss = loss + cfg.aux_loss_weight * (
                    weighted_cross_entropy(aux[0], y_tr[idx], batch_weight) +
                    weighted_cross_entropy(aux[1], y_tr[idx], batch_weight))

            # A model whose published objective carries its own penalty term
            # declares it here rather than having the training loop know about
            # that model.  RGNN's alpha*||A||_1 (eq. 11) is the only one so far;
            # a model without the method contributes nothing.
            penalty = getattr(model, "regularization", None)
            if penalty is not None:
                loss = loss + penalty()

            if adversarial and dom_logits is not None:
                hard = dom_tr[idx]
                # GRL already negates and scales the gradient reaching the feature
                # extractor, so the domain term is ADDED here.  Writing it as
                # `- lambda * L_d` (paper eq. 13) and also using a GRL would
                # double-negate.
                loss = loss + domain_classification_loss(
                    dom_logits, hard, mode=cfg.domain_training,
                    step=step, total_steps=total_steps,
                    epoch=epoch, total_epochs=schedule_epochs,
                    n_domains=n_domains)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            step += 1
        sched.step()

        if cfg.select_metric == "final":
            # The paper's protocol (section V-C) trains on all 19 other subjects and
            # holds nothing back, so there is no validation signal to select on or
            # stop against.  Run the pre-registered budget and report the last
            # epoch.  This is also the only way lambda and gamma can be functions
            # of a known total step count.
            history.append(float("nan"))
            continue

        val_pred = _predict(model, xe_va, xy_va, cfg.modality, batch)
        score = _metrics(val_pred, y_va, cfg.n_classes)[cfg.select_metric]
        history.append(score)

        if score > best["score"]:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    if cfg.select_metric == "final":
        best = {"score": float("nan"), "epoch": len(history), "state": None}
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    out = {"best_val": best["score"], "best_epoch": best["epoch"],
           "epochs_run": len(history), "val_history": history}
    if sd_clip is not None:
        out.update(_sd_diagnostics(model, xe_tr, sd_clip, sd_clip_label, batch))
    return out


def evaluate_once(model: nn.Module, test: OneShotTestSet, cfg: TrainConfig,
                  batch: int, capture_predictions: bool = False
                  ) -> Dict[str, object]:
    xe, xy, y = test.consume()
    n_bn = 0
    if cfg.tta == "bn":
        # Uses xe/xy only -- y stays untouched until the metric below.
        n_bn = adapt_bn(model, xe, xy, cfg.modality, batch)
    # The eye-gated encoder's claim is that it is READABLE -- which electrodes
    # the eye up-weights, for which emotion. The test set is one-shot, so the
    # gates are gathered during the single prediction pass rather than by a
    # second look at the test data.
    gates = [] if getattr(model, "eye_mode", "none") == "gate" else None
    logits = _predict_logits(model, xe, xy, cfg.modality, batch, gates=gates)
    pred = logits.argmax(1)
    out = _metrics(pred, y, cfg.n_classes)
    if gates:
        g = torch.cat(gates)                                 # (n_test, n_electrodes)
        out["gate_mean"] = [float(v) for v in g.mean(0).tolist()]
        out["gate_by_class"] = [
            [float(v) for v in g[y == c].mean(0).tolist()] if bool((y == c).any())
            else None
            for c in range(cfg.n_classes)]
    out["tta"] = cfg.tta
    out["tta_bn_layers"] = n_bn
    out["confusion"] = confusion(pred, y, cfg.n_classes)
    out["per_class_acc"] = [
        float((pred[y == c] == c).float().mean().item()) if bool((y == c).any()) else float("nan")
        for c in range(cfg.n_classes)]
    if cfg.modality == "both" and cfg.modality_dropout:
        # A model trained with modality dropout ran EEG-only on a share of its
        # steps, so it is an EEG-only model too. Scoring it with the eye
        # withheld asks the EEG-primary question: did training beside the eye
        # leave a better EEG path? Same consumed tensors, and after the
        # headline pass, whose logits it cannot touch.
        pe = _predict_logits(model, xe, xy, "eeg", batch).argmax(1)
        m = _metrics(pe, y, cfg.n_classes)
        out["eeg_only"] = {
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "per_class_acc": [
                float((pe[y == c] == c).float().mean().item()) if bool((y == c).any())
                else float("nan")
                for c in range(cfg.n_classes)]}
    if capture_predictions:
        # Kept as tensors until the replay worker writes a compressed NPZ.  The
        # normal JSON result path never enables this flag, so historical rows
        # remain compact and serialisable.
        out["_prediction_capture"] = {
            "y_true": y.detach().cpu(),
            "y_pred": pred.detach().cpu(),
            "logits": logits.detach().cpu(),
        }
    return out


# --------------------------------------------------------------------------- #
#  Job entry point
# --------------------------------------------------------------------------- #


def trainable_parameter_names(model) -> List[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def freeze_for_prompt_tuning(model, readout: str = "eeg") -> None:
    """Phase 2: freeze everything except the prompts and the readout head.

    Section IV-A: "freeze the entire backbone, tune only the emotional prompts
    and the single-modality classifier".  If anything else moves this stops being
    prompt tuning and the comparison against the paper is void, which is why
    tests assert the frozen weights are bit-identical afterwards.
    """
    if readout not in ("eeg", "eye"):
        raise ValueError(f"readout must be 'eeg' or 'eye' (a single modality), got {readout!r}")
    keep = (f"{readout}_prompt", f"head_{readout}")
    for name, p in model.named_parameters():
        p.requires_grad = any(k in name for k in keep)
    if not trainable_parameter_names(model):
        raise RuntimeError(
            f"nothing left trainable for readout={readout!r}: the model has no "
            f"{keep[0]} or {keep[1]} parameters. Was it built with prompt=True?")


def apply_intensity_filter(gpu, cfg, tr, va, te):
    """Drop low-evocation windows.  Returns the filtered splits and a record.

    ``scope='both'`` reproduces the paper's own filtering: the abstract states
    it filtered for high emotional evocation using the continuous labels. That
    changes the TASK -- neutral carries NaN and disappears, leaving 6 classes
    at chance 16.67% -- so a number from it is not comparable to an unfiltered
    one and the row records the threshold so no reader can mix them.

    ``scope='train'`` keeps the test set whole. That is the same task on the
    same test windows, so it IS comparable, and it asks a different question:
    does training only on clearly-evoked windows generalise better?
    """
    if not cfg.min_intensity:
        return tr, va, te, {"kept_train": int(len(tr)), "kept_test": int(len(te))}
    if gpu.intensity is None:
        raise RuntimeError(
            "--min-intensity needs prepared_release/sample_index.csv; the "
            "dataset was loaded without an intensity vector.")
    v = gpu.intensity
    keep = torch.nan_to_num(v, nan=float("-inf")) >= cfg.min_intensity

    def sel(idx):
        m = keep[idx]
        if not bool(m.any()):
            raise RuntimeError(
                f"--min-intensity {cfg.min_intensity} left a split empty. "
                "Nothing can be trained or scored on zero windows.")
        return idx[m]

    tr2, va2 = sel(tr), sel(va)
    te2 = sel(te) if cfg.intensity_scope == "both" else te
    return tr2, va2, te2, {"kept_train": int(len(tr2)), "kept_test": int(len(te2))}


def _mean_entropy(logits: torch.Tensor) -> float:
    p = F.softmax(logits, dim=1)
    return float(-(p * torch.log(p.clamp_min(1e-12))).sum(1).mean())


def _train_teacher(method, hp, cfg, data, batch, n_domains, dev) -> Dict[str, object]:
    """Train the in-fold teacher and score the training windows with it.

    Only ``data['train']`` and ``data['val']`` are touched: the test subject is
    in the one-shot test set, which this function never sees. Everything runs in
    a forked RNG with Python's and NumPy's states restored afterwards, so the
    student draws exactly the numbers the baseline job of the same seed draws.
    """
    if cfg.distill == "eye":
        tcfg = replace(cfg, modality="both", modality_dropout=TEACHER_MODALITY_DROPOUT,
                       distill="none", distill_conf=False)
    else:
        tcfg = replace(cfg, modality="eeg", distill="none", distill_conf=False)
    devices = ([dev.index if dev.index is not None else torch.cuda.current_device()]
               if dev.type == "cuda" else [])
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            teacher = build_model(method, hp, n_domains, adversarial=False,
                                  drop_rate=cfg.drop_rate, drop_path_rate=cfg.drop_path_rate,
                                  arch=tcfg.arch(method),
                                  eeg_dim=data["train"][0].shape[1],
                                  num_classes=cfg.n_classes).to(dev)
            fit = train_model(teacher, data, tcfg, hp, batch, False, n_domains)
            xe_tr, xy_tr, _ = data["train"]
            xe_va, xy_va, y_va = data["val"]
            logits_tr = _predict_logits(teacher, xe_tr, xy_tr, tcfg.modality, batch)
            logits_va = _predict_logits(teacher, xe_va, xy_va, tcfg.modality, batch)
            del teacher
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    return {"logits_train": logits_tr.detach(),
            "best_val": fit["best_val"], "best_epoch": fit["best_epoch"],
            "val_accuracy": float((logits_va.argmax(1) == y_va).float().mean()),
            "entropy_train": _mean_entropy(logits_tr),
            "entropy_val": _mean_entropy(logits_va)}


def run_fold(gpu: GpuData, fold: Fold, method: str, hp: Dict[str, float],
             seed: int, cfg: TrainConfig,
             _debug_capture: bool = False,
             _prediction_capture: bool = False) -> Dict[str, object]:
    """Train and evaluate one (method, fold, hp, seed) cell.  Returns a result row."""
    t0 = time.time()
    set_seed(seed)
    dev = torch.device(cfg.device)
    check_distill(method, cfg.modality, cfg.distill, cfg.distill_conf,
                  cfg.phases, cfg.mixup_alpha, cfg.modality_dropout)
    check_sd(method, cfg.modality, cfg.stim_disentangle, cfg.phases,
             cfg.mixup_alpha, cfg.distill, cfg.modality_dropout, cfg.sd_mode)
    check_align(cfg.align, cfg.normalizer)

    tr = torch.from_numpy(fold.train_idx).to(dev)
    va = torch.from_numpy(fold.val_idx).to(dev)
    te = torch.from_numpy(fold.test_idx).to(dev)
    tr, va, te = apply_window_select(gpu, cfg, tr, va, te)
    tr, va, te, kept = apply_intensity_filter(gpu, cfg, tr, va, te)

    stats = fold_norm_stats(gpu, cfg.normalizer, tr, fold, cfg.window_select)
    xe_tr, xy_tr = gpu.normalised(tr, cfg.normalizer, stats)
    xe_va, xy_va = gpu.normalised(va, cfg.normalizer, stats)
    xe_te, xy_te = gpu.normalised(te, cfg.normalizer, stats)
    if cfg.align == "coral":
        # Built from the TRAINING indices of this fold and every group's own
        # features -- no labels, no test-fold targets.
        maps = coral_maps(gpu, cfg.normalizer, tr, stats=stats)
        xe_tr = apply_coral(gpu, tr, xe_tr, maps)
        xe_va = apply_coral(gpu, va, xe_va, maps)
        xe_te = apply_coral(gpu, te, xe_te, maps)

    test = OneShotTestSet((xe_te, xy_te, gpu.y[te]))
    batch = cfg.batch_size(fold.cell)

    if len(fold.val_idx) == 0 and cfg.select_metric != "final":
        raise ValueError(
            f"{fold.key}: this fold has no validation subjects, so "
            f"select_metric={cfg.select_metric!r} has nothing to select on. Use "
            f"--select-metric final, which reports the last epoch of a "
            f"pre-registered budget -- the paper's own protocol.")

    phase1 = None
    teacher = None
    sd_clip = None
    adversarial = False
    domain_classifier_present = False
    debug = {}

    if method == "knn":
        if cfg.loss_weighting != "window":
            raise ValueError("loss weighting is not defined for KNN")
        if cfg.phases != 1:
            raise ValueError("knn has nothing to pre-train or freeze; use --phases 1")
        result = _knn_once(xe_tr, gpu.y[tr], test, cfg)
        n_params = 0
        fit = {"best_val": float("nan"), "best_epoch": -1, "epochs_run": 0, "val_history": []}
    else:
        # Adversarial training only makes sense when there is more than one
        # training domain, i.e. cross-subject cells.
        # S5 pools 20 subjects and is included: the hypothesis being tested is
        # that the paper ran maet_at under this split, so the adversary has to
        # behave the same way it does in the cells the paper calls cross-subject.
        # K = 20 domains there rather than 19, since no subject is held out.
        adversarial = method.endswith("_at") and fold.cell in ("S3", "S3p", "S4", "S5")
        train_subs = sorted(set(gpu.subject[tr].cpu().tolist()))
        n_domains = max(2, len(train_subs))
        two_phase = cfg.phases == 2
        # Before building: a vaswani run with --modality both and no eye mode
        # would otherwise train on EEG alone under a job_id that says 'both'.
        check_eye_modality(method, cfg.modality, cfg.eye_mode, cfg.modality_dropout)
        model = build_model(method, hp, n_domains, adversarial=adversarial,
                            prompt=cfg.prompt, drop_rate=cfg.drop_rate,
                            drop_path_rate=cfg.drop_path_rate,
                            arch=cfg.arch(method), eeg_dim=xe_tr.shape[1],
                            num_classes=cfg.n_classes).to(dev)
        domain_classifier_present = getattr(model, "domain_classifier", None) is not None
        if method == "maet" and (adversarial or domain_classifier_present):
            raise RuntimeError("MAET (w/o AT) unexpectedly activated a domain classifier")
        if cfg.stim_disentangle:
            sd_clip = _sd_train_clips(gpu, tr)
            model.enable_stim_disentangle(int(sd_clip[1].numel()),
                                          detach=(cfg.sd_mode == "detach"))
            model.to(dev)
        n_params = count_params(model)

        data = {"train": (xe_tr, xy_tr, gpu.y[tr]), "val": (xe_va, xy_va, gpu.y[va])}
        if sd_clip is not None:
            data["clip"], data["clip_label"] = sd_clip
        train_weight = sample_loss_weights(
            gpu.y[tr], gpu.subject[tr], gpu.clip_id[tr], cfg.loss_weighting)
        if train_weight is not None:
            data["train_weight"] = train_weight
        if adversarial:
            lut = {s: i for i, s in enumerate(train_subs)}
            data["domain"] = torch.tensor([lut[int(s)] for s in gpu.subject[tr].cpu().tolist()],
                                          device=dev, dtype=torch.long)
        if cfg.distill != "none":
            # The teacher sees only this fold's train/val tensors, in its own RNG
            # stream; the student below then trains exactly as the baseline would,
            # plus the distillation term.
            teacher = _train_teacher(method, hp, cfg, data, batch, n_domains, dev)
            data["teacher_logits"] = teacher["logits_train"]
        if two_phase:
            # Phase 1 -- the whole model on EEG + eye jointly, so the backbone
            # learns to handle multimodal input (section IV-A).
            phase1 = train_model(model, data, replace(cfg, modality="both"), hp, batch,
                                 adversarial, n_domains)
            # Phase 2 -- freeze the backbone, tune only the prompts and the
            # single-modality head.  Adversarial training is off: the trunk and the
            # domain classifier are both frozen, so a reversed gradient reaches
            # nothing it could change.
            freeze_for_prompt_tuning(model, readout=cfg.modality)
            if _debug_capture:
                debug["frozen_before"] = {n: p.detach().clone()
                                          for n, p in model.named_parameters()
                                          if not p.requires_grad}
                debug["tunable_before"] = {n: p.detach().clone()
                                           for n, p in model.named_parameters()
                                           if p.requires_grad}
                debug["buffers_before"] = {n: b.detach().clone()
                                           for n, b in model.named_buffers()}
            fit = train_model(model, data, cfg, hp, batch, False, n_domains,
                              frozen_backbone=True)
            if _debug_capture:
                seen = dict(model.named_parameters())
                debug["frozen_after"] = {n: seen[n].detach().clone()
                                         for n in debug["frozen_before"]}
                debug["tunable_after"] = {n: seen[n].detach().clone()
                                          for n in debug["tunable_before"]}
                bufs = dict(model.named_buffers())
                debug["buffers_after"] = {n: bufs[n].detach().clone()
                                          for n in debug["buffers_before"]}
        else:
            fit = train_model(model, data, cfg, hp, batch, adversarial, n_domains)
        result = evaluate_once(
            model, test, cfg, batch,
            capture_predictions=_prediction_capture)
        del model

    row = {
        "method": method,
        "adversarial_active": bool(adversarial),
        "domain_classifier_present": bool(domain_classifier_present),
        "verified": is_verified(method),
        "cell": fold.cell,
        "fold_key": fold.key,
        "test_subject": fold.test_subject,
        "round": fold.round_idx,
        "seed": seed,
        "normalizer": cfg.normalizer,
        "align": cfg.align,
        "modality": cfg.modality,
        "select_metric": cfg.select_metric,
        "lr_schedule": cfg.lr_schedule,
        "warmup_epochs": cfg.warmup_epochs,
        "harness": harness_version(),
        "phases": cfg.phases,
        "prompt": bool(cfg.prompt),
        "drop_rate": cfg.drop_rate,
        "drop_path_rate": cfg.drop_path_rate,
        "grad_clip": cfg.grad_clip,
        "max_epochs": cfg.max_epochs,
        "schedule_epochs": cfg.schedule_epochs or cfg.max_epochs,
        # Provenance for the architecture arms.  Without these a results
        # directory mixing arms cannot be separated back out from the rows.
        "fusion_readout": cfg.fusion_readout,
        "domain_readout": cfg.domain_readout,
        "fusion_norm": bool(cfg.fusion_norm),
        "fusion_mode": cfg.fusion_mode,
        "min_intensity": cfg.min_intensity,
        "intensity_scope": cfg.intensity_scope if cfg.min_intensity else None,
        "window_select": cfg.window_select,
        "kept_train": kept["kept_train"],
        "kept_test": kept["kept_test"],
        "aux_loss_weight": cfg.aux_loss_weight,
        "modality_dropout": cfg.modality_dropout,
        "tta": cfg.tta,
        "maet_semantics": cfg.maet_semantics,
        "domain_training": cfg.domain_training,
        "weight_decay_scope": cfg.weight_decay_scope,
        "loss_weighting": cfg.loss_weighting,
        "mixup_alpha": cfg.mixup_alpha,
        "input_noise": cfg.input_noise,
        "channel_dropout": cfg.channel_dropout,
        "tta_bn_layers": result.get("tta_bn_layers", 0),
        "phase1_epochs": int(phase1["epochs_run"]) if phase1 else 0,
        "phase1_best_val": float(phase1["best_val"]) if phase1 else float("nan"),
        "phase1_modality": "both" if phase1 else None,
        "eye_dims": getattr(gpu, "eye_dims", "all"),
        "hp": dict(hp),
        "n_params": n_params,
        "sizes": fold.sizes(),
        "test_clips": list(fold.test_clips),
        "n_train_clips": len(fold.train_clips),
        # Provenance: without these a results directory mixing --n-val-subjects
        # values cannot be separated back out (job_id distinguishes them, rows did not).
        "n_val_subjects": len(fold.val_subjects),
        "n_train_subjects": len(fold.train_subjects),
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "per_class_acc": result["per_class_acc"],
        # Only on eye-gated rows (the gates) and modality-dropout rows (the
        # score with the eye withheld), so every other row keeps its exact shape.
        **{k: result[k] for k in ("gate_mean", "gate_by_class", "eeg_only")
           if k in result},
        "confusion": result["confusion"],
        "best_val": fit["best_val"],
        "best_epoch": fit["best_epoch"],
        "epochs_run": fit["epochs_run"],
        "seconds": round(time.time() - t0, 2),
        # Only on distillation rows, so every other row keeps its exact shape.
        **({"distill": cfg.distill, "distill_conf": bool(cfg.distill_conf),
            "distill_weight": DISTILL_WEIGHT, "distill_temp": DISTILL_TEMP,
            "teacher_best_val": teacher["best_val"],
            "teacher_best_epoch": teacher["best_epoch"],
            "teacher_val_accuracy": teacher["val_accuracy"],
            "teacher_entropy_train": teacher["entropy_train"],
            "teacher_entropy_val": teacher["entropy_val"]} if teacher else {}),
        # Only on SD-MAET rows, so every other row keeps its exact shape.
        **({"stim_disentangle": True, "sd_mode": cfg.sd_mode,
            "sd_proto_weight": SD_PROTO_WEIGHT, "sd_proto_temp": SD_PROTO_TEMP,
            "sd_stim_weight": SD_STIM_WEIGHT, "sd_orth_weight": SD_ORTH_WEIGHT,
            "n_sd_clips": int(sd_clip[1].numel()),
            "clip_spread": fit["clip_spread"],
            # proto trains no video branch, so its head has nothing to report.
            "clip_head_acc": (fit["clip_head_acc"] if cfg.sd_mode != "proto"
                              else None)} if cfg.stim_disentangle else {}),
    }

    if _debug_capture:
        row["_debug_backbone"] = (debug.get("frozen_before", {}),
                                  debug.get("frozen_after", {}))
        row["_debug_tunable"] = (debug.get("tunable_before", {}),
                                 debug.get("tunable_after", {}))
        row["_debug_buffers"] = (debug.get("buffers_before", {}),
                                  debug.get("buffers_after", {}))
    if _prediction_capture and "_prediction_capture" in result:
        row["_prediction_capture"] = result["_prediction_capture"]
    return row


def run_validation_fold(gpu: GpuData, fold: Fold, method: str,
                        hp: Dict[str, float], seed: int,
                        cfg: TrainConfig) -> Dict[str, object]:
    """Fit one inner-selection candidate without materialising outer-test data.

    ``run_fold`` necessarily evaluates the outer subject once.  Reusing it for
    hyperparameter selection therefore evaluates the same test subject 18 times,
    even if the caller promises not to look at those scores.  This entry point
    never indexes ``fold.test_idx`` and emits no outer metric; its artifact can
    safely drive a later one-shot retraining/evaluation stage.

    Table V contains both MAET and MAET+AT rows. ``linear``, ``transformer``,
    and ``vaswani`` are additionally accepted for an explicitly diagnostic,
    outer-blind model ladder. The Transformer adaptations remain unverified
    because the SEED-VII paper does not specify DE tokenisation/classification.
    """
    if method not in ("linear", "transformer", "vaswani", "maet", "maet_at"):
        raise ValueError(
            "validation-only selection supports "
            "linear|transformer|vaswani|maet|maet_at only")
    if cfg.phases != 1 or cfg.modality != "eeg":
        raise ValueError("strict Table-V selection is one-phase EEG-only")
    if cfg.window_select != "all:all":
        raise ValueError("--window-select is wired into run_fold only")
    if cfg.select_metric == "final" or len(fold.val_idx) == 0:
        raise ValueError("validation-only selection requires a non-empty validation set")

    t0 = time.time()
    set_seed(seed)
    dev = torch.device(cfg.device)
    tr = torch.from_numpy(fold.train_idx).to(dev)
    va = torch.from_numpy(fold.val_idx).to(dev)

    stats = fold_norm_stats(gpu, cfg.normalizer, tr, fold, cfg.window_select)
    xe_tr, xy_tr = gpu.normalised(tr, cfg.normalizer, stats)
    xe_va, xy_va = gpu.normalised(va, cfg.normalizer, stats)
    batch = cfg.batch_size(fold.cell)

    train_subs = sorted(set(gpu.subject[tr].cpu().tolist()))
    adversarial = method == "maet_at"
    n_domains = max(2, len(train_subs))
    model = build_model(
        method, hp, n_domains, adversarial=adversarial, prompt=False,
        drop_rate=cfg.drop_rate, drop_path_rate=cfg.drop_path_rate,
        arch=cfg.arch(method), eeg_dim=xe_tr.shape[1],
        num_classes=cfg.n_classes).to(dev)
    domain_classifier_present = getattr(model, "domain_classifier", None) is not None
    if method == "maet" and (adversarial or domain_classifier_present):
        raise RuntimeError("MAET (w/o AT) unexpectedly activated a domain classifier")
    n_params = count_params(model)
    lut = {s: i for i, s in enumerate(train_subs)}
    data = {
        "train": (xe_tr, xy_tr, gpu.y[tr]),
        "val": (xe_va, xy_va, gpu.y[va]),
    }
    train_weight = sample_loss_weights(
        gpu.y[tr], gpu.subject[tr], gpu.clip_id[tr], cfg.loss_weighting)
    if train_weight is not None:
        data["train_weight"] = train_weight
    if adversarial:
        data["domain"] = torch.tensor(
            [lut[int(s)] for s in gpu.subject[tr].cpu().tolist()],
            device=dev, dtype=torch.long)
    fit = train_model(model, data, cfg, hp, batch, adversarial, n_domains)
    del model

    return {
        "selection_only": True,
        "outer_test_read": False,
        "method": method,
        "adversarial_active": bool(adversarial),
        "domain_classifier_present": bool(domain_classifier_present),
        "verified": is_verified(method),
        "cell": fold.cell,
        "fold_key": fold.key,
        "test_subject": fold.test_subject,
        "seed": seed,
        "normalizer": cfg.normalizer,
        "modality": cfg.modality,
        "select_metric": cfg.select_metric,
        "lr_schedule": cfg.lr_schedule,
        "warmup_epochs": cfg.warmup_epochs,
        "grad_clip": cfg.grad_clip,
        "max_epochs": cfg.max_epochs,
        "schedule_epochs": cfg.schedule_epochs or cfg.max_epochs,
        # Architecture/provenance fields are required even for validation-only
        # artifacts.  Screens compare alternative domain readouts without ever
        # evaluating the outer subject; omitting the readout here would make two
        # functionally different models indistinguishable in the saved rows.
        "domain_readout": cfg.domain_readout,
        "fusion_readout": cfg.fusion_readout,
        "maet_semantics": cfg.maet_semantics,
        "domain_training": cfg.domain_training,
        "weight_decay_scope": cfg.weight_decay_scope,
        "loss_weighting": cfg.loss_weighting,
        "hp": dict(hp),
        "n_params": n_params,
        "sizes": fold.sizes(),
        "n_val_subjects": len(fold.val_subjects),
        "n_train_subjects": len(fold.train_subjects),
        "best_val": fit["best_val"],
        "best_epoch": fit["best_epoch"],
        "epochs_run": fit["epochs_run"],
        "seconds": round(time.time() - t0, 2),
    }


def _knn_once(xe_tr: torch.Tensor, y_tr: torch.Tensor, test: OneShotTestSet,
              cfg: TrainConfig, k: int = 1) -> Dict[str, object]:
    """1-NN on the training features -- the floor row of Tables III and V."""
    xe_te, _, y_te = test.consume()
    preds = []
    for i in range(0, xe_te.size(0), 1024):
        d = torch.cdist(xe_te[i:i + 1024], xe_tr)
        nn_idx = d.topk(k, largest=False).indices
        votes = y_tr[nn_idx]
        preds.append(torch.mode(votes, dim=1).values if k > 1 else votes[:, 0])
    pred = torch.cat(preds)
    out = _metrics(pred, y_te, cfg.n_classes)
    out["confusion"] = confusion(pred, y_te, cfg.n_classes)
    out["per_class_acc"] = [
        float((pred[y_te == c] == c).float().mean().item()) if bool((y_te == c).any()) else float("nan")
        for c in range(cfg.n_classes)]
    return out
