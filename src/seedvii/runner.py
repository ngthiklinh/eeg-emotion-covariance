"""Job enumeration and the multi-worker runner.

Every (method, cell, fold, hp, seed, normalizer) combination is one job, written
as one JSONL row.  Nothing is aggregated here and nothing is maximised over --
:mod:`seedvii.stats` does all reduction from the raw rows, so the training run
has no opportunity to select on test.

Parallelism: MAET at d_e=64 is ~60k parameters, far too small to saturate a GPU
on its own.  Several worker processes share each device; that is where the real
speed-up is, not in per-run micro-optimisation.

Restartable: completed job ids are read back from the existing JSONL files and
skipped, so a killed run resumes where it stopped.

Usage
-----
::

    python -m seedvii.runner --data-dir /data/SEED-VII --preset option_a --dry-run
    python -m seedvii.runner --data-dir /data/SEED-VII --preset option_a \\
        --gpus 0,1 --workers-per-gpu 6 --out results/run1
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import (WINDOW_SELECTS, ALIGN_KINDS, CELL_DOC, CELLS, MAX_EPOCHS, NORMALIZERS, N_LOCO_ROUNDS,
                     EYE_DIM_GROUPS, GRAD_CLIP, N_VAL_SUBJECTS, SWEEP_METHODS,
                     WARMUP_EPOCHS, HP_GRIDS, hp_grid, hp_key)
from .data import load_all
from .datasets import DATASETS, get_spec
from .splits import build_folds

#: ``linear`` is offered deliberately, and only as a probe. It is the diagnostic
#: floor its own class docstring describes -- no hidden width, no activation, no
#: tokenisation -- so a run of it answers one question and no other: how much of
#: this feature set is linearly decodable across subjects? That is the one
#: reading of a representation that owes nothing to any architecture.
ALL_S3_METHODS = ("knn", "linear", "transformer", "gcnca", "gcnca_bibm", "maet", "maet_at",
                  "vaswani", "vaswani_at", "rgnn", "rgnn_at", "hcnn", "hcnn_at")
#: Methods the paper lists that are not implemented here -- see models._UNIMPLEMENTED.
#: ``rgnn`` and ``hcnn`` left this tuple when their own papers were read; their
#: adversarial variants must be listed too, or --methods refuses at startup with
#: "unknown value" while models.py happily builds them. That happened: a run of
#: rgnn_at died at the command line while rgnn and hcnn completed beside it.
MISSING_S3_METHODS = ("clisa",)


@dataclass(frozen=True)
class Job:
    cell: str
    seed: int
    fold_pos: int
    method: str
    hp_pos: int
    normalizer: str
    modality: str
    n_val_subjects: int = N_VAL_SUBJECTS
    eye_dims: str = "all"
    phases: int = 1
    prompt: bool = False
    drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    select_metric: str = "macro_f1"
    lr_schedule: str = "cosine"
    warmup_epochs: int = WARMUP_EPOCHS
    # Architecture arms.  Defaults reproduce the published model exactly.
    fusion_readout: str = "cls"
    domain_readout: str = "cls"
    fusion_norm: bool = False
    fusion_mode: str = "sum"
    min_intensity: float = 0.0
    intensity_scope: str = "both"
    max_epochs: int = MAX_EPOCHS
    schedule_epochs: Optional[int] = None
    aux_loss_weight: float = 0.0
    modality_dropout: float = 0.0
    tta: str = "none"
    grad_clip: float = GRAD_CLIP
    maet_semantics: str = "repo"
    domain_training: str = "paper_step"
    weight_decay_scope: str = "split"
    #: Unit equalised in the emotion loss. Clips run 13-87 windows, so the
    #: default lets a long clip supply ~7x the gradient of a short one.
    loss_weighting: str = "window"
    #: Input-space augmentation. Every regularizer before these was
    #: parameter-space and moved S3 by +-0.5 pp; these act on the examples.
    mixup_alpha: float = 0.0
    input_noise: float = 0.0
    channel_dropout: float = 0.0
    #: Spatial arms.  Appended at the end of the field list on purpose: every
    #: existing positional Job(...) call keeps its meaning.
    spatial_prior: Optional[str] = None
    spatial_delta: float = 0.06
    token_axis: str = "channel"
    #: Which feature array the run was built from.  Run-wide rather than
    #: per-job, but it belongs on Job for the same reason max_epochs does: two
    #: runs that measure different numbers must not share a job_id.
    feature: str = "de_LDS"
    #: Eye conditioning of the channel-token encoder; see models.EYE_MODES.
    eye_mode: str = "none"
    #: In-fold distillation into the EEG-only student; see train.check_distill.
    distill: str = "none"
    distill_conf: bool = False
    #: SD-MAET; see train.check_sd.
    stim_disentangle: bool = False
    sd_mode: str = "full"
    #: Which hyper-parameter grid hp_pos indexes; "wide" appends to "paper".
    hp_grid_name: str = "paper"
    #: Label-free subject alignment after the normaliser; see train.check_align.
    align: str = "none"
    #: RGNN's own constants: the L1 strength on its adjacency (eq. 11) and the
    #: distance calibration of that adjacency's initial values on this
    #: montage's coordinates.  Last in the field list, after align, because
    #: enumerate_jobs builds Job(...) POSITIONALLY: an insertion anywhere above
    #: shifts every argument after it, and the first attempt at this put them
    #: before `feature` and handed the feature name to rgnn_l1.
    rgnn_l1: float = 0.0
    rgnn_delta: float = 0.06
    #: HCNN: which band's own network, or None for all five as input channels.
    hcnn_band: Optional[int] = None
    #: Which registered dataset (seedvii.datasets). Last, for the same
    #: positional-construction reason given at rgnn_l1.
    dataset: str = "seedvii"
    #: PREREG A9, Part 3; see config.WINDOW_SELECTS. After ``dataset`` for the
    #: positional-construction reason given at rgnn_l1.
    window_select: str = "all:all"

    def id(self, fold_key: str) -> str:
        hp = "-" if self.method == "knn" else hp_key(hp_grid(self.hp_grid_name)[self.hp_pos])
        base = (f"{self.cell}|{self.seed}|{fold_key}|{self.method}|{hp}"
                f"|{self.normalizer}|{self.modality}")
        # Only appended when non-default: adding these unconditionally would
        # orphan every row already on disk and silently re-run finished sweeps.
        if self.n_val_subjects != N_VAL_SUBJECTS:
            base = f"{base}|v{self.n_val_subjects}"
        if self.eye_dims != "all":
            base = f"{base}|e{self.eye_dims}"
        if self.phases != 1:
            base = f"{base}|p{self.phases}"
        if self.prompt:
            base = f"{base}|prompt"
        if self.drop_rate or self.drop_path_rate:
            base = f"{base}|d{self.drop_rate:g}_{self.drop_path_rate:g}"
        if self.lr_schedule != "cosine":
            base = f"{base}|l{self.lr_schedule}"
        if self.warmup_epochs != WARMUP_EPOCHS:
            base = f"{base}|w{self.warmup_epochs}"
        if self.select_metric != "macro_f1":
            # Without this, final-epoch rows collide with best-checkpoint rows and
            # resume silently skips the new protocol entirely.
            base = f"{base}|s{self.select_metric}"
        # Same rule as every suffix above: appended only when non-default, so
        # every row already on disk keeps its id and resume still works.
        if self.fusion_readout != "cls":
            base = f"{base}|fr{self.fusion_readout}"
        if self.domain_readout != "cls":
            base = f"{base}|dr{self.domain_readout}"
        if self.fusion_norm:
            base = f"{base}|fn"
        if self.fusion_mode != "sum":
            base = f"{base}|fm{self.fusion_mode}"
        if self.min_intensity:
            base = f"{base}|mi{self.min_intensity:g}{self.intensity_scope[0]}"
        # Without these two the training horizon was invisible to the id, so a
        # 15-epoch run resumed into a 50-epoch directory would have been
        # skipped as already done and returned the old numbers silently.
        if self.max_epochs != MAX_EPOCHS:
            base = f"{base}|me{self.max_epochs}"
        if self.schedule_epochs is not None and self.schedule_epochs != self.max_epochs:
            base = f"{base}|se{self.schedule_epochs}"
        # Same rule as every suffix: appended only when non-default, so rows
        # already on disk keep their id and resume still works.
        # Without this a run on recomputed features resumed into a released-
        # feature directory matches every id, is skipped as done, and returns
        # the old numbers under the new flag.
        if self.feature != "de_LDS":
            base = f"{base}|f{self.feature}"
        if self.eye_mode != "none":
            base = f"{base}|em{self.eye_mode}"
        if self.distill != "none":
            base = f"{base}|kd{self.distill}"
        if self.distill_conf:
            base = f"{base}|kc"
        if self.stim_disentangle:
            # "full" keeps the first run's "|sd", so those ids stand.
            base = f"{base}|sd{'' if self.sd_mode == 'full' else self.sd_mode}"
        if self.align != "none":
            base = f"{base}|al{self.align}"
        if self.spatial_prior is not None:
            base = f"{base}|sp{self.spatial_prior}{self.spatial_delta:g}"
        if self.token_axis != "channel":
            base = f"{base}|ta{self.token_axis}"
        if self.rgnn_l1:
            base = f"{base}|rl{self.rgnn_l1:g}"
        if self.method in ("rgnn", "rgnn_at") and self.rgnn_delta != 0.06:
            base = f"{base}|rd{self.rgnn_delta:g}"
        if self.hcnn_band is not None:
            base = f"{base}|hb{self.hcnn_band}"
        # Last, and only off SEED-VII, so every SEED-VII id stands. Two datasets'
        # results must never share an id, or resume would skip one as done.
        if self.dataset != "seedvii":
            base = f"{base}|ds{self.dataset}"
        if self.aux_loss_weight:
            base = f"{base}|a{self.aux_loss_weight:g}"
        if self.modality_dropout:
            base = f"{base}|md{self.modality_dropout:g}"
        if self.tta != "none":
            base = f"{base}|t{self.tta}"
        if self.grad_clip != GRAD_CLIP:
            base = f"{base}|gc{self.grad_clip:g}"
        if self.maet_semantics != "repo":
            base = f"{base}|ms{self.maet_semantics}"
        if self.domain_training != "paper_step":
            base = f"{base}|dt{self.domain_training}"
        if self.weight_decay_scope != "split":
            base = f"{base}|wd{self.weight_decay_scope}"
        if self.loss_weighting != "window":
            base = f"{base}|lw{self.loss_weighting}"
        if self.mixup_alpha:
            base = f"{base}|mx{self.mixup_alpha:g}"
        if self.input_noise:
            base = f"{base}|in{self.input_noise:g}"
        if self.channel_dropout:
            base = f"{base}|cd{self.channel_dropout:g}"
        if self.window_select != "all:all":
            base = f"{base}|ws{self.window_select.replace(':', '-')}"
        return base


def enumerate_jobs(*, cells: Sequence[str], methods_per_cell: Dict[str, Sequence[str]],
                   seeds: Sequence[int], normalizers: Sequence[str],
                   modality: str, n_folds: Dict[Tuple[str, int], int],
                   n_val_subjects: int = N_VAL_SUBJECTS,
                   eye_dims: str = "all", phases: int = 1,
                   prompt: bool = False,
                   drop_rate: float = 0.0,
                   drop_path_rate: float = 0.0,
                   select_metric: str = "macro_f1",
                   lr_schedule: str = "cosine",
                   warmup_epochs: int = WARMUP_EPOCHS,
                   fusion_readout: str = "cls",
                   domain_readout: str = "cls",
                   fusion_norm: bool = False,
                   fusion_mode: str = "sum",
                   min_intensity: float = 0.0,
                   intensity_scope: str = "both",
                   max_epochs: int = MAX_EPOCHS,
                   schedule_epochs: Optional[int] = None,
                   aux_loss_weight: float = 0.0,
                   modality_dropout: float = 0.0,
                   tta: str = "none",
                   grad_clip: float = GRAD_CLIP,
                   maet_semantics: str = "repo",
                   domain_training: str = "paper_step",
                   weight_decay_scope: str = "split",
                   loss_weighting: str = "window",
                   mixup_alpha: float = 0.0,
                   input_noise: float = 0.0,
                   channel_dropout: float = 0.0,
                   spatial_prior: Optional[str] = None,
                   spatial_delta: float = 0.06,
                   token_axis: str = "channel",
                   rgnn_l1: float = 0.0,
                   rgnn_delta: float = 0.06,
                   hcnn_band: Optional[int] = None,
                   feature: str = "de_LDS",
                   hp_positions: Optional[Sequence[int]] = None,
                   eye_mode: str = "none",
                   distill: str = "none",
                   distill_conf: bool = False,
                   stim_disentangle: bool = False,
                   sd_mode: str = "full",
                   hp_grid_name: str = "paper",
                   align: str = "none",
                   dataset: str = "seedvii",
                   window_select: str = "all:all") -> List[Job]:
    """Enumerate jobs **fold-major**, so a partial run is still analysable.

    Cell-outermost ordering finishes all 4320 S3p jobs before the first S4 job.
    A run killed at the halfway mark then holds zero S4 rows, and the primary
    endpoint -- a paired S3p-minus-S4 contrast over subjects -- cannot be
    computed at all until the very end.  S3p and S4 share the same
    ``(round, subject)`` fold indexing, so advancing fold position first means
    both sides of every pair land together and the gap is readable at any point.
    """
    grid = hp_grid(hp_grid_name)
    jobs: List[Job] = []
    for seed in seeds:
        for fold_pos in range(max(n_folds[(c, seed)] for c in cells)):
            for cell in cells:
                if fold_pos >= n_folds[(cell, seed)]:
                    continue        # a short cell (S3 has 20 folds) just runs out
                for method in methods_per_cell[cell]:
                    # KNN has no hyper-parameters; running it 18 times would
                    # produce 18 identical rows.
                    # A screening run can fix the configuration instead of
                    # sweeping all 18.  hp_pos is already part of job_id via
                    # hp_key, so a narrowed sweep cannot collide with a full one
                    # -- it is a subset of the same ids, and resuming a full
                    # sweep later simply fills in the rest.
                    positions = ([0] if method == "knn"
                                 else (hp_positions if hp_positions is not None
                                       else range(len(grid))))
                    for hp_pos in positions:
                        for norm in normalizers:
                            jobs.append(Job(cell, seed, fold_pos, method, hp_pos, norm,
                                            modality, n_val_subjects, eye_dims,
                                            phases, prompt, drop_rate, drop_path_rate,
                                            select_metric, lr_schedule,
                                            warmup_epochs,
                                            fusion_readout, domain_readout,
                                            fusion_norm, fusion_mode,
                                            min_intensity, intensity_scope,
                                            max_epochs, schedule_epochs,
                                            aux_loss_weight,
                                            modality_dropout, tta, grad_clip,
                                            maet_semantics, domain_training,
                                            weight_decay_scope, loss_weighting,
                                            mixup_alpha, input_noise,
                                            channel_dropout,
                                            spatial_prior, spatial_delta,
                                            token_axis, feature, eye_mode,
                                            distill, distill_conf,
                                            stim_disentangle, sd_mode,
                                            hp_grid_name, align,
                                            rgnn_l1, rgnn_delta, hcnn_band,
                                            dataset, window_select=window_select))
    return jobs


#: A long run tolerates the odd transient CUDA OOM -- the fix to ``_completed_ids``
#: means those are retried on the next resume.  Above this share of jobs,
#: something is systematically wrong and the caller must not treat the run as
#: having succeeded.
MAX_FAIL_FRAC = 0.01


def failure_exit_code(n_done: int, n_fail: int,
                      max_fail_frac: float = MAX_FAIL_FRAC) -> int:
    """0 if the run is healthy, 1 if too large a share of jobs failed.

    Without this a sweep in which *every* job failed still exited 0, because the
    worker caught each exception, wrote an error row and carried on.
    """
    total = n_done + n_fail
    if total == 0:
        return 0            # nothing attempted: every job was already complete
    return 1 if n_fail / total > max_fail_frac else 0


def subsample_jobs(jobs: Sequence[Job], limit: int) -> List[Job]:
    """Take ``limit`` jobs spread over every (cell, method) pair, not a prefix.

    A prefix is the wrong sample for a pre-flight check: the job list is grouped
    by cell, so ``jobs[:40]`` under ``option_a`` never leaves S3 -- and S3 is the
    one cell that exercises neither the leave-one-clip-out round construction nor
    the stimulus-held-out code path, which is where the defects actually were.
    """
    jobs = list(jobs)
    if limit <= 0 or limit >= len(jobs):
        return jobs

    groups: Dict[Tuple[str, str], List[Job]] = {}
    for j in jobs:
        groups.setdefault((j.cell, j.method), []).append(j)

    picked: List[Job] = []
    ring = list(groups.values())
    pos = 0
    while len(picked) < limit:
        progressed = False
        for g in ring:
            if pos < len(g):
                picked.append(g[pos])
                progressed = True
                if len(picked) == limit:
                    return picked
        if not progressed:
            break
        pos += 1
    return picked


class OutDirLock:
    """Refuse to run two runners against one ``--out`` directory.

    Two concurrent runners write the same ``worker_NNN.jsonl`` filenames and
    recompute the same ``job_id``s, so the second one buys nothing and halves
    the throughput of the first.  The lock lives in the output directory rather
    than in a wrapper script, so it holds however the runner was invoked.

    A lock whose pid is gone is reclaimed: a killed run must not leave a
    directory that needs manual cleanup before it can be resumed.
    """

    NAME = ".runner.lock"

    def __init__(self, out_dir: str, allow_concurrent: bool = False):
        self.out_dir = out_dir
        self.path = os.path.join(out_dir, self.NAME)
        self.allow_concurrent = allow_concurrent
        self.acquired = False

    def _holder(self) -> Optional[int]:
        try:
            with open(self.path) as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            return None

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)          # signal 0 tests existence without signalling
        except ProcessLookupError:
            return False
        except PermissionError:
            return True              # exists, owned by someone else
        return True

    def __enter__(self) -> "OutDirLock":
        if self.allow_concurrent:
            return self
        os.makedirs(self.out_dir, exist_ok=True)
        holder = self._holder()
        if holder is not None and self._alive(holder):
            raise RuntimeError(
                f"another seedvii.runner (pid {holder}) is already running against "
                f"{self.out_dir}. Stop it (pkill -9 -f seedvii.runner, then check "
                f"nvidia-smi for orphaned workers), use a different --out, or pass "
                f"--allow-concurrent if you really mean to share the directory.")
        with open(self.path, "w") as fh:
            fh.write(f"{os.getpid()}\n")
        self.acquired = True
        return self

    def __exit__(self, *exc) -> bool:
        if self.acquired and self._holder() == os.getpid():
            try:
                os.unlink(self.path)
            except OSError:
                pass
        return False


def preset_option_a() -> Dict[str, Sequence[str]]:
    """Addendum D4 option (a): all methods on S3, three methods everywhere else."""
    return {
        "S3": ALL_S3_METHODS,
        "S3p": SWEEP_METHODS,
        "S4": SWEEP_METHODS,
        "S2": SWEEP_METHODS,
        "S1": SWEEP_METHODS,
    }


# --------------------------------------------------------------------------- #
#  Worker
# --------------------------------------------------------------------------- #

def _completed_ids(out_dir: str) -> set:
    done = set()
    if not os.path.isdir(out_dir):
        return done
    for fn in os.listdir(out_dir):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(out_dir, fn)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if "error" in row:
                        # A failure is not a completion.  Counting it as one made
                        # a single transient OOM permanent: the documented
                        # "re-invoke the identical command" would skip the job
                        # forever instead of retrying it.
                        continue
                    done.add(row["job_id"])
                except (json.JSONDecodeError, KeyError):
                    continue        # truncated final line after a kill
    return done


def cell_doc(cell, spec):
    """CELL_DOC is written for SEED-VII (80 clips, the paper's numbers); off it,
    describe the cell from the dataset's own clip count."""
    if spec.name == "seedvii":
        return CELL_DOC[cell]
    n = len(spec.all_clips)
    return {"S3": f"{spec.name}: LOSO, all {n} clips both sides",
            "S3p": f"{spec.name}: LOSO, {n} clips minus a round, test clips SEEN",
            "S4": f"{spec.name}: LOSO, {n} clips minus a round, test clips UNSEEN"}[cell]


def check_dataset(args) -> None:
    """Off SEED-VII only the matched LOSO cells, MAET, the linear probe, the
    transformer and EEG are wired.

    Everything else either reads eye features these datasets do not have,
    assumes SEED-VII's seven classes, or needs folds (S1, S2, S5, S2p) that
    only exist for SEED-VII. Refused before any data is loaded.
    """
    if args.dataset == "seedvii":
        return
    if args.preset:
        raise SystemExit(f"--dataset {args.dataset}: --preset is not wired here")
    cells = [c for c in (args.cells or "S3").split(",") if c]
    if set(cells) - {"S3", "S3p", "S4"}:
        raise SystemExit(f"--dataset {args.dataset}: only S3, S3p and S4 are "
                         f"defined, got {cells}")
    methods = [m for m in (args.methods or "maet_at").split(",") if m]
    # Amendments A3 and A4 (docs/port/PREREG.md) port the linear probe and the
    # transformer; one method per run.
    if methods not in (["maet"], ["linear"], ["transformer"]):
        raise SystemExit(f"--dataset {args.dataset}: only --methods maet, linear or "
                         f"transformer is wired, got {methods}")
    if args.modality != "eeg":
        raise SystemExit(f"--dataset {args.dataset} has no eye features: use "
                         f"--modality eeg")
    for flag, off in (("stim_disentangle", False), ("distill", "none"),
                      ("distill_conf", False), ("min_intensity", 0.0),
                      ("spatial_prior", None), ("eye_mode", "none"),
                      ("modality_dropout", 0.0)):
        if getattr(args, flag, off) != off:
            raise SystemExit(f"--dataset {args.dataset}: "
                             f"--{flag.replace('_', '-')} is not wired here")


def config_for_job(job: Job, args, device: str) -> "TrainConfig":
    """Build the TrainConfig for one job.

    Extracted so it can be tested. Twice a new flag reached ``Job.id`` -- making
    rows look distinct -- while never reaching ``TrainConfig``, so the setting was
    inert and the experiment silently measured the default. Anything that varies
    per job must be read from ``job``; only run-wide settings come from ``args``.
    """
    from .train import TrainConfig
    return TrainConfig(
        n_classes=get_spec(job.dataset).n_classes,
        # per-job: these appear in job_id, so they must appear here too
        normalizer=job.normalizer,
        modality=job.modality,
        phases=job.phases,
        prompt=job.prompt,
        drop_rate=job.drop_rate,
        drop_path_rate=job.drop_path_rate,
        fusion_readout=job.fusion_readout,
        domain_readout=job.domain_readout,
        fusion_norm=job.fusion_norm,
        fusion_mode=job.fusion_mode,
        min_intensity=job.min_intensity,
        intensity_scope=job.intensity_scope,
        aux_loss_weight=job.aux_loss_weight,
        modality_dropout=job.modality_dropout,
        tta=job.tta,
        grad_clip=job.grad_clip,
        maet_semantics=job.maet_semantics,
        domain_training=job.domain_training,
        weight_decay_scope=job.weight_decay_scope,
        loss_weighting=job.loss_weighting,
        mixup_alpha=job.mixup_alpha,
        input_noise=job.input_noise,
        channel_dropout=job.channel_dropout,
        spatial_prior=job.spatial_prior,
        spatial_delta=job.spatial_delta,
        token_axis=job.token_axis,
        eye_mode=job.eye_mode,
        distill=job.distill,
        distill_conf=job.distill_conf,
        stim_disentangle=job.stim_disentangle,
        sd_mode=job.sd_mode,
        align=job.align,
        # getattr, not args.data_dir: config_for_job is called from tests with a
        # minimal namespace, and a missing attribute there would be an
        # AttributeError rather than the "no prior requested" it means.
        rgnn_l1=job.rgnn_l1,
        rgnn_delta=job.rgnn_delta,
        hcnn_band=job.hcnn_band,
        window_select=job.window_select,
        # RGNN reads the same file as the spatial prior, for its graph rather
        # than for an attention bias, and without setting --spatial-prior.
        montage_path=(os.path.join(getattr(args, "data_dir", "") or "",
                                   "channel_62_pos.locs")
                      if job.spatial_prior
                      or job.method in ("rgnn", "rgnn_at", "hcnn", "hcnn_at")
                      else None),
        # run-wide
        max_epochs=job.max_epochs,
        schedule_epochs=job.schedule_epochs,
        patience=args.patience,
        select_metric=job.select_metric,
        lr_schedule=job.lr_schedule,
        warmup_epochs=job.warmup_epochs,
        device=device,
    )


def _parent_gone(parent_pid: Optional[int]) -> bool:
    """True once the runner that spawned this worker has died.

    Workers are spawned, non-daemon processes that each hold their own job list,
    and their command line is ``python -c from multiprocessing.spawn ...`` --
    nothing that names the run. So ``pkill -f <runner args>`` killed only the
    runner, and every worker ran on as an orphan: one set for more than two
    days, writing results nobody was reading while a new run competed with it
    for the GPU. An orphan is reparented, so its parent pid changes; that is
    the one signal that survives even SIGKILL of the runner.
    """
    return parent_pid is not None and os.getppid() != parent_pid


def _reap_on_signal(procs) -> None:
    """Make SIGTERM or SIGINT to the runner take its workers down with it.

    The worker-side check only fires between jobs; this makes an ordinary
    ``kill`` of the runner stop everything at once. Exit status is 128 + the
    signal number, the shell's convention for 'killed by signal'.
    """
    def handler(signum, frame):
        for pr in procs:
            if pr.pid is not None and pr.is_alive():
                pr.terminate()
        for pr in procs:
            if pr.pid is not None:
                pr.join(timeout=10)
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handler)


def _worker(rank: int, world: int, args: argparse.Namespace, jobs: List[Job],
            device: str, parent_pid: Optional[int] = None) -> None:
    import torch

    from .intensity import load_intensity
    from .train import GpuData, TrainConfig, run_fold

    torch.backends.cudnn.benchmark = True
    if device.startswith("cuda"):
        torch.cuda.set_device(int(device.split(":")[1]))

    ds = load_all(args.data_dir, cache_dir=args.cache_dir, feature=args.feature,
                  spec=get_spec(getattr(args, "dataset", "seedvii")))
    intensity = None
    if getattr(args, "min_intensity", 0.0):
        # Counts come from the dataset that was actually loaded, so the
        # alignment guard compares the index against these features rather
        # than against an assumption about them.
        import collections

        counts = collections.Counter(
            (int(a), int(b)) for a, b in zip(ds.subject, ds.clip_id))
        intensity = load_intensity(args.data_dir, ds.subject, ds.clip_id,
                                   dict(counts))
    gpu = GpuData(ds, device=device, eye_dims=args.eye_dims, intensity=intensity)

    done = _completed_ids(args.out) if args.resume else set()
    out_path = os.path.join(args.out, f"worker_{rank:03d}.jsonl")
    os.makedirs(args.out, exist_ok=True)

    grids = {n: hp_grid(n) for n in HP_GRIDS}
    fold_cache: Dict[Tuple[str, int], list] = {}
    n_done = n_skip = n_fail = 0
    t0 = time.time()

    with open(out_path, "a", buffering=1) as fh:
        for i, job in enumerate(jobs):
            if i % world != rank:
                continue
            if _parent_gone(parent_pid):
                print(f"[w{rank}] runner {parent_pid} is gone -- stopping rather "
                      f"than running on as an orphan", flush=True)
                break
            key = (job.cell, job.seed)
            if key not in fold_cache:
                folds = build_folds(ds, job.cell, job.seed, n_rounds=args.rounds,
                                    n_val_subjects=job.n_val_subjects)
                for f in folds:
                    f.check(ds)
                fold_cache[key] = folds
            fold = fold_cache[key][job.fold_pos]

            job_id = job.id(fold.key)
            if job_id in done:
                n_skip += 1
                continue

            cfg = config_for_job(job, args, device)
            try:
                row = run_fold(gpu, fold, job.method, grids[job.hp_grid_name][job.hp_pos], job.seed, cfg)
                row["job_id"] = job_id
                fh.write(json.dumps(row) + "\n")
                n_done += 1
            except Exception:                                   # noqa: BLE001
                n_fail += 1
                fh.write(json.dumps({"job_id": job_id, "error": traceback.format_exc(limit=6),
                                     "method": job.method, "cell": job.cell}) + "\n")

            if rank == 0 and n_done and n_done % 25 == 0:
                rate = n_done / (time.time() - t0)
                mine = sum(1 for k in range(len(jobs)) if k % world == rank)
                eta = (mine - n_done - n_skip) / max(rate, 1e-9) / 3600
                print(f"[w{rank}] {n_done} done, {n_skip} skipped, {n_fail} failed, "
                      f"{rate:.2f} job/s, eta {eta:.1f} h (this worker)", flush=True)

    print(f"[w{rank}] finished: {n_done} done, {n_skip} skipped, {n_fail} failed", flush=True)

    code = failure_exit_code(n_done, n_fail, args.max_fail_frac)
    if code:
        print(f"[w{rank}] FAILING: {n_fail} of {n_done + n_fail} attempted jobs "
              f"failed (over {args.max_fail_frac:.1%}). Read the error rows in "
              f"{out_path} before re-queueing.", flush=True)
        raise SystemExit(code)


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--out", default="results/run1")
    p.add_argument("--feature", default="de_LDS",
                   help="key prefix in EEG_Features/{sid}.mat. 'de_LDS' and 'de' "
                        "are the released arrays; anything else is a feature set "
                        "made by scripts/extract_de.py. Not a fixed choices list: "
                        "the point of that script is to add names. The value is "
                        "part of job_id AND of the .npz cache key, so a new name "
                        "can neither collide with old rows nor read a stale cache.")
    p.add_argument("--preset", choices=["option_a"], default=None,
                   help="option_a: all methods on S3, %s elsewhere" % ",".join(SWEEP_METHODS))
    p.add_argument("--dataset", default="seedvii", choices=list(DATASETS),
                   help="seedvii (default), faced or emoeegmc. Off SEED-VII only "
                        "MAET on S3/S3p/S4 with --modality eeg is wired.")
    p.add_argument("--cells", default=None, help="comma list from %s" % ",".join(CELLS))
    p.add_argument("--methods", default=None, help="comma list, applied to every cell")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--drop-rate", type=float, default=0.0,
                   help="dropout in the FFN and projection layers. The official "
                        "defaults are 0.0; every cross-subject run peaks at epoch ~7 "
                        "of 50 and then gains nothing, which is overfitting to the "
                        "training subjects.")
    p.add_argument("--drop-path", type=float, default=0.0,
                   help="stochastic depth rate, linearly ramped across the 3 blocks.")
    p.add_argument("--fusion-readout", default="cls", choices=["cls", "pooled"],
                   help="A1. 'cls' is the published behaviour: the multimodal path "
                        "reads the 2 cls tokens and DISCARDS all 10 view tokens, while "
                        "the unimodal paths pool the view tokens and exclude cls. That "
                        "asymmetry is why eye-only (44.02%%) beats EEG+eye (41.00%%) on "
                        "S3. 'pooled' makes the multimodal readout the same kind as the "
                        "unimodal one. Multimodal only.")
    p.add_argument("--domain-readout", default="cls", choices=["cls", "pooled"],
                   help="R3. 'cls' is published: in EEG-only mode the adversary reads "
                        "x[:,0] while the classifier reads x[:,1:].mean(1), so the "
                        "reversed gradient aligns a token the head never sees. 'pooled' "
                        "points the adversary at what the head consumes. Needs maet_at.")
    p.add_argument("--min-intensity", type=float, default=0.0,
                   help="keep only windows whose emotional-evocation intensity "
                        "is at least this. The paper's abstract says it filtered "
                        "on these continuous labels. ANY positive value removes "
                        "the neutral class, whose intensity is NaN, so the task "
                        "becomes 6-way and chance moves to 16.67%%.")
    p.add_argument("--window-select", default="all:all", choices=list(WINDOW_SELECTS),
                   help="PREREG A9, Part 3: '<train>:<test>' window selection by "
                        "position within each clip (all, last7, spread7). "
                        "Validation follows the training rule.")
    p.add_argument("--intensity-scope", default="both", choices=["both", "train"],
                   help="'both' filters train/val/test, reproducing the paper's "
                        "procedure but changing the task. 'train' leaves the "
                        "test set whole, which stays comparable to every "
                        "unfiltered number here.")
    p.add_argument("--fusion-mode", default="sum",
                   choices=["sum", "gated", "bilinear"],
                   help="fusion readout family. 'sum' is the released "
                        "Eq. (6)-(7): one scalar per modality, so within a "
                        "sample one modality dominates the whole vector and "
                        "a cross-modal conjunction has no term to live in.")
    p.add_argument("--fusion-norm", action="store_true",
                   help="A4. LayerNorm each branch before the fusion gate, whose linear "
                        "score is otherwise computed on unequalised scales.")
    p.add_argument("--aux-loss-weight", type=float, default=0.0,
                   help="A2. beta on L_eeg + L_eye via head_eeg/head_eye, which receive "
                        "no gradient at all in multimodal mode today. Multimodal only.")
    p.add_argument("--modality-dropout", type=float, default=0.0,
                   help="A3. P(drop EEG) = P(drop eye) per batch. Stops over-reliance on "
                        "one branch and buys robustness to a missing eye tracker. "
                        "Multimodal only.")
    p.add_argument("--tta", default="none", choices=["none", "bn"],
                   help="C. 'bn' recomputes BatchNorm running statistics on the test "
                        "subject's own unlabeled features before predicting. Label-free "
                        "and transductive, same argument as per_subject. Note the audit "
                        "measured ~0 gain under per_subject (which already absorbs part "
                        "of it) and +6.2pp under fit_train -- run it under both.")
    p.add_argument("--prompt", action="store_true",
                   help="enable emotional prompt tuning in Phase 2. Section V-A scopes "
                        "it to Section V-B only, so it is OFF for cross-subject. Phase 2 "
                        "still runs without it: the stage also trains the "
                        "single-modality classifier, which multimodal training never "
                        "touches.")
    p.add_argument("--phases", type=int, default=1, choices=[1, 2],
                   help="2 runs the paper's two-phase procedure: Phase 1 trains the "
                        "whole model on EEG+eye, then the backbone is frozen and only "
                        "the emotional prompts and the --modality readout head are "
                        "tuned. Roughly doubles the cost per job.")
    p.add_argument("--eye-dims", default="all", choices=list(EYE_DIM_GROUPS),
                   help="which eye dimensions the model may see. Only dims 1-12 "
                        "(pupil diameter) are PCA-corrected across all subjects, so "
                        "nopupil isolates leak-free eye kinematics. Masked dims are "
                        "zeroed, not removed, so the input shape never changes.")
    p.add_argument("--n-val-subjects", type=int, default=N_VAL_SUBJECTS,
                   help=f"subjects held out for inner-validation on cross-subject "
                        f"cells (default {N_VAL_SUBJECTS}). The official model.py "
                        f"defaults to num_domains=19, implying the authors used all "
                        f"19 non-test subjects for training.")
    p.add_argument("--rounds", type=int, default=None,
                   help=f"leave-one-clip-out rounds for S2/S3p/S4 (default: the "
                        f"dataset's own, {N_LOCO_ROUNDS} for SEED-VII). Fewer is addendum D4 option (c): a "
                        f"cheaper screen. Rounds are a prefix of the full "
                        f"schedule, so a later full run resumes over these rows.")
    p.add_argument("--normalizers", default="fit_train",
                   help="comma list from %s. Running both doubles the budget." % ",".join(NORMALIZERS))
    p.add_argument("--modality", default="eeg", choices=["eeg", "eye", "both"])
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--schedule-epochs", type=int, default=None,
                   help="horizon for t/T domain schedules. Defaults to --max-epochs. "
                        "Final retraining may stop at a validation-selected earlier "
                        "epoch while preserving the original search horizon.")
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--grad-clip", type=float, default=GRAD_CLIP,
                   help="global gradient-norm clipping threshold; 0 disables it. "
                        "The paper and official cross-subject example do not "
                        "report clipping, so the paper-literal run passes 0.")
    p.add_argument("--maet-semantics", default="repo",
                   choices=["repo", "repo_readme", "paper"],
                   help="Resolve documented paper/repository mismatches. 'repo' "
                        "preserves model.py; 'repo_readme' changes only LayerNorm "
                        "eps to the README's 1e-6; 'paper' additionally implements "
                        "Eq. (1)-(3) with v content projections and one gate, uses "
                        "sqrt(d_e) in Eq. (5), and activates Mix-FFN for EEG-only.")
    p.add_argument("--domain-training", default="paper_step",
                   choices=["paper_step", "readme_epoch"],
                   help="Domain-adversarial schedule/loss semantics. paper_step follows "
                        "Eq. (11)/(13) per optimizer step; readme_epoch follows the "
                        "authors' GitHub README example once per epoch.")
    p.add_argument("--mixup-alpha", type=float, default=0.0,
                   help="Beta(a,a) mixup of feature pairs and their labels. The "
                        "one regularizer that removes the ability to memorise a "
                        "single training point, which is what S1=99.30%% next to "
                        "S2p=46.54%% looks like. Try 0.2-0.4.")
    p.add_argument("--input-noise", type=float, default=0.0,
                   help="additive Gaussian sigma on the z-scored DE features.")
    p.add_argument("--channel-dropout", type=float, default=0.0,
                   help="P(zero one electrode across all 5 bands). Coherent per "
                        "channel, which is what a bad electrode looks like. EEG only.")
    p.add_argument("--loss-weighting", default="window",
                   choices=["window", "clip", "class", "clip_class"],
                   help="unit whose contribution the emotion loss equalises. The "
                        "release holds 13-87 windows per clip, so the default "
                        "'window' lets a long clip supply ~7x the gradient of a "
                        "short one -- and pooled over 16 subjects that imbalance "
                        "compounds. The paper does not state which was used.")
    p.add_argument("--weight-decay-scope", default="split", choices=["split", "all"],
                   help="AdamW grouping, which is not published. split exempts "
                        "bias/norm/special tokens; all applies weight decay to every "
                        "trainable parameter.")
    p.add_argument("--lr-schedule", default="cosine", choices=["cosine", "constant"],
                   help="Section V-A specifies AdamW and a set of rates and says nothing "
                        "about a schedule, so 'constant' is the simplest faithful "
                        "reading. Ours is cosine, and correcting its horizon was worth "
                        "+6.3 pp -- the largest single effect measured.")
    p.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS,
                   help="0 disables warmup. With warmup fixed at 10, a 10-epoch budget "
                        "is entirely ramp, so sweeping the budget also sweeps the warmup "
                        "fraction.")
    p.add_argument("--select-metric", default="macro_f1",
                   choices=["macro_f1", "accuracy", "final"],
                   help="how the reported model is chosen. macro_f1/accuracy pick the "
                        "best checkpoint on inner-validation. 'final' reports the last "
                        "epoch of a pre-registered budget and ignores validation -- the "
                        "paper's protocol, which trains on all 19 other subjects and "
                        "holds nothing back (section V-C).")
    p.add_argument("--gpus", default="0", help="comma list of cuda indices, or 'cpu'")
    p.add_argument("--workers-per-gpu", type=int, default=4)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-concurrent", action="store_true",
                   help="permit a second runner on the same --out. Off by default: "
                        "two runners share worker_NNN.jsonl names and recompute the "
                        "same jobs, halving throughput for no gain.")
    p.add_argument("--eye-mode", default="none", choices=["none", "late", "gate"],
                   help="channel-token encoder only, with --modality both. 'gate': "
                        "the eye signal weights each electrode's token per sample "
                        "and has no other route to the classifier; 'late': an eye "
                        "embedding added to the readout. Both start as exact "
                        "no-ops, so the model begins EEG-only.")
    p.add_argument("--align", default="none", choices=list(ALIGN_KINDS),
                   help="label-free subject alignment applied after the normaliser: "
                        "'coral' whitens each (subject, session) by its own covariance "
                        "and recolours it with the fold's training pool. Uses no "
                        "labels, only feature distributions -- the same argument "
                        "per_session already carries.")
    p.add_argument("--distill", default="none", choices=["none", "eye", "self"],
                   help="train an in-fold teacher and distil it into this EEG-only "
                        "student: 'eye' = MAET + eye + modality dropout 0.3, 'self' = "
                        "MAET EEG-only (the control). The test subject stays unseen.")
    p.add_argument("--distill-conf", action="store_true",
                   help="weight each window's distillation term by the teacher's "
                        "confidence (after CMCRD), normalised by the total weight")
    p.add_argument("--stim-disentangle", action="store_true",
                   help="SD-MAET: a training-time video branch holds video identity "
                        "so the emotion branch -- the only path at test -- cannot "
                        "lean on it. MAET, EEG only.")
    p.add_argument("--sd-mode", default="full", choices=["full", "detach", "proto"],
                   help="with --stim-disentangle: 'detach' makes the video branch a "
                        "probe that sends no gradient into the trunk; 'proto' drops "
                        "the video branch and keeps the cross-video prototypes")
    p.add_argument("--hp-grid", default="paper", choices=list(HP_GRIDS),
                   help="'wide' appends 18 configurations to the paper's 18 -- width "
                        "128, and a 1e-3 learning rate. Positions 0-17 keep their "
                        "meaning, so existing rows and ids are untouched.")
    p.add_argument("--hp-positions", default="",
                   help="comma-separated indices into the 18-configuration grid, "
                        "e.g. '4'. Default sweeps all 18. A screen that fixes the "
                        "configuration costs 18x less and still pairs over all 20 "
                        "subjects; report it as a screen, since the grid mean and "
                        "the inner-validation selection both need the full sweep.")
    p.add_argument("--spatial-prior", default=None, choices=["rgnn"],
                   help="add RGNN's min(1, delta/d^2) scalp-geometry prior as a "
                        "LEARNABLE additive attention bias, gamma starting at "
                        "zero so the model begins as the unbiased encoder. "
                        "Channel-token methods only (vaswani, vaswani_at): MAET "
                        "collapses all 62 electrodes in its first Linear and has "
                        "no spatial axis to bias.")
    p.add_argument("--spatial-delta", type=float, default=0.06,
                   help="delta in the RGNN adjacency; only used with "
                        "--spatial-prior")
    p.add_argument("--rgnn-l1", type=float, default=0.0,
                   help="alpha on ||A||_1 in RGNN's objective (eq. 11). Zero "
                        "leaves the adjacency unpenalised, which is a row of "
                        "the paper's own ablation. --methods rgnn/rgnn_at only.")
    p.add_argument("--rgnn-delta", type=float, default=0.06,
                   help="delta in RGNN's initial adjacency min(1, delta/d^2). "
                        "The published 5 belongs to their coordinate scale; on "
                        "this montage's unit-sphere coordinates run "
                        "scripts/calibrate_delta.py for the value meeting their "
                        "own 20 %% density criterion. --methods rgnn/rgnn_at only.")
    p.add_argument("--hcnn-band", type=int, default=None, choices=[1, 2, 3, 4, 5],
                   help="build HCNN as the paper does, one network per "
                        "frequency band (1=delta .. 5=gamma). Default trains "
                        "one network with the five bands as input channels, "
                        "which is the adaptation this harness's single feature "
                        "vector needs. --methods hcnn/hcnn_at only.")
    p.add_argument("--token-axis", default="channel", choices=["channel", "band"],
                   help="'channel' = 62 tokens of 5 bands, 'band' = 5 tokens of "
                        "62 channels. Identical parameter count, so this isolates "
                        "whether keeping the spatial axis is worth anything.")
    p.add_argument("--sec-per-job", type=float, default=2.5,
                   help="for the dry-run time estimate only")
    p.add_argument("--limit", type=int, default=0,
                   help="cap the job list for a smoke run, sampled across every "
                        "cell and method rather than taken as a prefix")
    p.add_argument("--max-fail-frac", type=float, default=MAX_FAIL_FRAC,
                   help="exit nonzero if more than this share of attempted jobs fail")
    args = p.parse_args(argv)
    check_dataset(args)

    hp_positions = None
    if args.hp_positions.strip():
        n = len(hp_grid(args.hp_grid))
        hp_positions = [int(x) for x in args.hp_positions.split(",") if x.strip()]
        bad = [i for i in hp_positions if not 0 <= i < n]
        if bad:
            p.error(f"--hp-positions {bad} out of range; the grid has {n} "
                    f"configurations, indices 0..{n - 1}")

    # The feature suffix is "f" + name. A name starting with r, n or m reads
    # back as the fr / fn / fm suffix, and readers would mistake a feature arm
    # for a fusion arm.
    from .arms import _by_code
    if args.feature != "de_LDS" and _by_code([f"f{args.feature}"]) != {"f": args.feature}:
        p.error(f"--feature {args.feature!r}: its job_id suffix f{args.feature} "
                f"reads back as a different flag; rename the feature set")

    # Before any data is loaded: a distilled run that cannot be what its job_id
    # says should cost nothing.
    if args.distill != "none" or args.distill_conf:
        from .train import check_distill
        for m in [m for m in (args.methods or "").split(",") if m] or ["(preset)"]:
            try:
                check_distill(m, args.modality, args.distill, args.distill_conf,
                              args.phases, args.mixup_alpha, args.modality_dropout)
            except ValueError as exc:
                p.error(str(exc))
    if args.align != "none":
        from .train import check_align
        for norm in args.normalizers.split(","):
            check_align(args.align, norm.strip())
    if args.stim_disentangle or args.sd_mode != "full":
        from .train import check_sd
        for m in [m for m in (args.methods or "").split(",") if m] or ["(preset)"]:
            try:
                check_sd(m, args.modality, args.stim_disentangle, args.phases,
                         args.mixup_alpha, args.distill, args.modality_dropout,
                         args.sd_mode)
            except ValueError as exc:
                p.error(str(exc))

    if args.preset == "option_a":
        methods_per_cell = preset_option_a()
        cells = ["S3", "S2", "S1", "S3p", "S4"]      # cheap/validating cells first
    else:
        cells = (args.cells or "S3").split(",")
        methods = (args.methods or "maet_at").split(",")
        methods_per_cell = {c: methods for c in cells}

    seeds = [int(s) for s in args.seeds.split(",")]
    normalizers = args.normalizers.split(",")

    # Validate the free-form comma lists at startup.  These reach the innermost
    # loop before anything checks them, so an unknown value costs a whole sweep
    # of identical tracebacks -- one per job -- instead of one line here.  That
    # is exactly how a `--normalizers per_session` run against a harness without
    # it produced 360 error rows and a "rows: 360/360" progress line.
    for name, given, known in (
            ("--normalizers", normalizers, NORMALIZERS),
            ("--cells", cells, CELLS),
            ("--methods", methods_per_cell.get(cells[0], ()),
             tuple(ALL_S3_METHODS) + tuple(MISSING_S3_METHODS)),
    ):
        bad = [v for v in given if v not in known]
        if bad:
            sys.exit(f"{name}: unknown value(s) {bad}. Known: {', '.join(known)}. "
                     f"Refusing at startup -- an unknown value here fails once per "
                     f"job deep inside run_fold, which looks like a full run that "
                     f"produced no usable rows.")

    if args.n_val_subjects == 0 and args.select_metric != "final":
        sys.exit("--n-val-subjects 0 holds no subjects back, so there is nothing for "
                 "--select-metric to select on. Pass --select-metric final, which "
                 "reports the last epoch of a pre-registered budget.")
    if args.n_val_subjects < 0:
        sys.exit("--n-val-subjects cannot be negative.")
    if args.grad_clip < 0:
        sys.exit("--grad-clip cannot be negative (use 0 to disable clipping).")
    if args.schedule_epochs is not None and args.schedule_epochs < args.max_epochs:
        sys.exit("--schedule-epochs cannot be smaller than --max-epochs.")
    if args.maet_semantics != "repo":
        requested = set((args.methods or "maet_at").split(","))
        if not requested.issubset({"maet", "maet_at"}):
            sys.exit("--maet-semantics changes only MAET. Use --methods maet and/or "
                     "maet_at, or restore --maet-semantics repo.")
    if args.rgnn_l1 or args.rgnn_delta != 0.06:
        requested = set((args.methods or "maet_at").split(","))
        if not requested.issubset({"rgnn", "rgnn_at"}):
            sys.exit("--rgnn-l1 and --rgnn-delta belong to RGNN's own objective "
                     "and adjacency. Use --methods rgnn and/or rgnn_at, or "
                     "drop the flags.")
    if args.hcnn_band is not None:
        requested = set((args.methods or "maet_at").split(","))
        if not requested.issubset({"hcnn", "hcnn_at"}):
            sys.exit("--hcnn-band builds HCNN's per-band network. Use "
                     "--methods hcnn and/or hcnn_at, or drop the flag.")
    if args.domain_training != "paper_step":
        requested = set((args.methods or "maet_at").split(","))
        if not requested or not all(m.endswith("_at") for m in requested):
            sys.exit("--domain-training changes only adversarial methods. Use "
                     "--methods maet_at, or restore --domain-training paper_step.")

    if args.phases == 2 and args.modality == "both":
        sys.exit("--phases 2 tunes a single-modality readout head, so --modality must "
                 "be 'eeg' or 'eye'. Phase 1 always trains on both modalities; "
                 "--modality names what Phase 2 reads out.")
    for _n, _v in (("--mixup-alpha", args.mixup_alpha),
                   ("--input-noise", args.input_noise),
                   ("--channel-dropout", args.channel_dropout)):
        if _v < 0:
            sys.exit(f"{_n} cannot be negative.")
    if not 0.0 <= args.channel_dropout < 1.0:
        sys.exit("--channel-dropout is a probability; it must be in [0, 1).")

    if "S2p" in cells and args.select_metric != "final":
        sys.exit("S2p is the paper's subject-dependent protocol, which holds out no "
                 "validation clips -- there is nothing for --select-metric to select "
                 "on. Pass --select-metric final.")

    if args.phases == 2 and "knn" in (args.methods or ""):
        sys.exit("--phases 2 has nothing to pre-train or freeze for knn.")

    # Architecture arms.  Each of these would otherwise record a distinct job_id
    # while measuring the default -- the exact failure mode that hid --drop-rate
    # for a whole sweep.  Refuse the combination instead of running it.
    multimodal_only = [
        ("--fusion-readout pooled", args.fusion_readout != "cls"),
        ("--aux-loss-weight", bool(args.aux_loss_weight)),
        ("--modality-dropout", bool(args.modality_dropout)),
        ("--fusion-norm", bool(args.fusion_norm)),
        ("--fusion-mode", args.fusion_mode != "sum"),
    ]
    for flag, on in multimodal_only:
        if on and args.modality != "both":
            sys.exit(f"{flag} only affects the multimodal fusion path, but "
                     f"--modality is {args.modality!r}. Pass --modality both, or "
                     f"drop the flag -- otherwise the run records a distinct "
                     f"job_id while measuring the published default.")
    if args.aux_loss_weight < 0:
        sys.exit("--aux-loss-weight cannot be negative.")
    if not 0.0 <= args.modality_dropout <= 0.5:
        sys.exit("--modality-dropout is P(drop EEG) = P(drop eye), so it must be in "
                 "[0, 0.5]; above 0.5 the two branches would together consume more "
                 "than all the probability mass.")
    if args.domain_readout != "cls":
        methods = args.methods or ""
        if not any(m.endswith("_at") for m in methods.split(",") if m):
            sys.exit("--domain-readout only changes where the domain adversary reads "
                     "from, and no adversarial method was requested. Pass --methods "
                     "maet_at, or drop the flag.")

    ds = load_all(args.data_dir, cache_dir=args.cache_dir, feature=args.feature,
                  spec=get_spec(args.dataset))
    print(ds.summary(), flush=True)

    n_folds: Dict[Tuple[str, int], int] = {}
    for cell in cells:
        for seed in seeds:
            folds = build_folds(ds, cell, seed, n_rounds=args.rounds,
                                n_val_subjects=args.n_val_subjects)
            for f in folds:
                f.check(ds)
            n_folds[(cell, seed)] = len(folds)
            if seed == seeds[0]:
                sizes = np.array([[*f.sizes().values()] for f in folds])
                print(f"  {cell}: {len(folds):4d} folds  "
                      f"train {sizes[:,0].min()}-{sizes[:,0].max()}  "
                      f"val {sizes[:,1].min()}-{sizes[:,1].max()}  "
                      f"test {sizes[:,2].min()}-{sizes[:,2].max()}   {cell_doc(cell, ds.spec)}", flush=True)

    jobs = enumerate_jobs(cells=cells, methods_per_cell=methods_per_cell, seeds=seeds,
                          normalizers=normalizers, modality=args.modality, n_folds=n_folds,
                          n_val_subjects=args.n_val_subjects,
                          eye_dims=args.eye_dims, phases=args.phases,
                          prompt=args.prompt,
                          drop_rate=args.drop_rate,
                          drop_path_rate=args.drop_path,
                          select_metric=args.select_metric,
                          lr_schedule=args.lr_schedule,
                          warmup_epochs=args.warmup_epochs,
                          fusion_readout=args.fusion_readout,
                          domain_readout=args.domain_readout,
                          fusion_norm=args.fusion_norm,
                          fusion_mode=args.fusion_mode,
                          min_intensity=args.min_intensity,
                          intensity_scope=args.intensity_scope,
                          max_epochs=args.max_epochs,
                          schedule_epochs=args.schedule_epochs,
                          aux_loss_weight=args.aux_loss_weight,
                          modality_dropout=args.modality_dropout,
                          tta=args.tta,
                          grad_clip=args.grad_clip,
                          maet_semantics=args.maet_semantics,
                          domain_training=args.domain_training,
                          weight_decay_scope=args.weight_decay_scope,
                          loss_weighting=args.loss_weighting,
                          mixup_alpha=args.mixup_alpha,
                          input_noise=args.input_noise,
                          channel_dropout=args.channel_dropout,
                          spatial_prior=args.spatial_prior,
                          spatial_delta=args.spatial_delta,
                          token_axis=args.token_axis,
                          rgnn_l1=args.rgnn_l1,
                          rgnn_delta=args.rgnn_delta,
                          hcnn_band=args.hcnn_band,
                          feature=args.feature,
                          hp_positions=hp_positions,
                          eye_mode=args.eye_mode,
                          distill=args.distill,
                          distill_conf=args.distill_conf,
                          stim_disentangle=args.stim_disentangle,
                          sd_mode=args.sd_mode,
                          hp_grid_name=args.hp_grid,
                          align=args.align,
                          dataset=args.dataset,
                          window_select=getattr(args, "window_select", "all:all"))
    jobs = subsample_jobs(jobs, args.limit)
    # Checked here, before any worker starts, rather than failing every job one
    # by one: each of these combinations would otherwise record a job_id that
    # names something the run does not measure.
    from .models import check_eye_modality
    for combo in sorted({(j.method, j.modality, j.eye_mode, j.modality_dropout)
                         for j in jobs}):
        try:
            check_eye_modality(*combo)
        except ValueError as exc:
            p.error(str(exc))

    print(f"\ntotal jobs: {len(jobs)}", flush=True)
    per_cell: Dict[str, int] = {}
    for j in jobs:
        per_cell[j.cell] = per_cell.get(j.cell, 0) + 1
    for c, n in sorted(per_cell.items()):
        print(f"  {c}: {n}")
    print(f"estimated: {len(jobs) * args.sec_per_job / 3600:.1f} GPU-hours "
          f"at {args.sec_per_job}s/job (single stream)")
    if MISSING_S3_METHODS and args.preset == "option_a":
        print(f"\nNOTE: {', '.join(MISSING_S3_METHODS)} are not implemented "
              f"(see seedvii/models.py::_UNIMPLEMENTED). The C0 paired test will "
              f"cover {len(ALL_S3_METHODS)} of the paper's 8 methods.")
    if args.dry_run:
        return 0

    with OutDirLock(args.out, allow_concurrent=args.allow_concurrent):
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "manifest.json"), "w") as fh:
            json.dump({"argv": sys.argv, "args": vars(args), "n_jobs": len(jobs),
                       "cells": cells, "methods_per_cell": {k: list(v) for k, v in methods_per_cell.items()},
                       "seeds": seeds, "normalizers": normalizers,
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh, indent=2)

        if args.gpus == "cpu":
            devices = ["cpu"] * args.workers_per_gpu
        else:
            gpu_ids = [int(g) for g in args.gpus.split(",")]
            devices = [f"cuda:{g}" for g in gpu_ids for _ in range(args.workers_per_gpu)]
        world = len(devices)
        print(f"\nlaunching {world} workers on {devices}", flush=True)

        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker,
                             args=(r, world, args, jobs, devices[r], os.getpid()))
                 for r in range(world)]
        # Installed before any start(), so no signal can land in a window where
        # a worker exists and the runner does not yet know to reap it.
        _reap_on_signal(procs)
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()

        codes = [pr.exitcode for pr in procs]
        print(f"workers exited with {codes}")
        return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:          # OutDirLock: a guard, not a crash
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
