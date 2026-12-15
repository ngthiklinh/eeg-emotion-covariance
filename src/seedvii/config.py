"""Constants, the verified clip->emotion table, and the hyper-parameter grid.

The stimulus order below is carried over verbatim from ``1.py:_SESSION_EMOTIONS``
and has been checked against Fig. 1 of the paper (rendered from the PDF; the
figure is vector art, not text).  All four sessions match:

    S1  H N D S A | A S D N H | H N D S A | A S D N H
    S2  A S F N U | U N F S A | A S F N U | U N F S A
    S3  H U D F A | A F D U H | H U D F A | A F D U H
    S4  D S F U H | H U F S D | D S F U H | H U F S D

which yields 12 clips for each of the six basic emotions and 8 for neutral.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

# ---------------------------------------------------------------- dimensions
EEG_DIM = 310          # 62 channels x 5 bands (DE)
EYE_DIM = 33
N_CLASSES = 7
N_SUBJECTS = 20
CHANCE = 1.0 / N_CLASSES   # 14.29 % -- print this on every results table

# ---------------------------------------------------------------- labels
EMOTION_MAP: Dict[str, int] = {
    "neutral": 0, "happy": 1, "sad": 2,
    "fear": 3, "disgust": 4, "surprise": 5, "anger": 6,
}
INV_EMOTION_MAP = {v: k for k, v in EMOTION_MAP.items()}

SESSION_RANGES: List[List[int]] = [
    list(range(1, 21)),
    list(range(21, 41)),
    list(range(41, 61)),
    list(range(61, 81)),
]

_SESSION_EMOTIONS: List[List[str]] = [
    ["happy", "neutral", "disgust", "sad", "anger", "anger", "sad", "disgust", "neutral", "happy",
     "happy", "neutral", "disgust", "sad", "anger", "anger", "sad", "disgust", "neutral", "happy"],
    ["anger", "sad", "fear", "neutral", "surprise", "surprise", "neutral", "fear", "sad", "anger",
     "anger", "sad", "fear", "neutral", "surprise", "surprise", "neutral", "fear", "sad", "anger"],
    ["happy", "surprise", "disgust", "fear", "anger", "anger", "fear", "disgust", "surprise", "happy",
     "happy", "surprise", "disgust", "fear", "anger", "anger", "fear", "disgust", "surprise", "happy"],
    ["disgust", "sad", "fear", "surprise", "happy", "happy", "surprise", "fear", "sad", "disgust",
     "disgust", "sad", "fear", "surprise", "happy", "happy", "surprise", "fear", "sad", "disgust"],
]

#: clip_id (1..80) -> emotion class 0..6
CLIP_LABEL: Dict[int, int] = {
    clip_id: EMOTION_MAP[emo]
    for rng, emos in zip(SESSION_RANGES, _SESSION_EMOTIONS)
    for clip_id, emo in zip(rng, emos)
}

#: clip_id -> session index 0..3
CLIP_SESSION: Dict[int, int] = {
    clip_id: s for s, rng in enumerate(SESSION_RANGES) for clip_id in rng
}

#: emotion class -> ascending list of its clip ids.  12 entries for the six
#: basic emotions, 8 for neutral.  This ordering defines the leave-one-clip-out
#: round index (see splits.loco_rounds).
CLIPS_BY_EMOTION: Dict[int, List[int]] = {
    cls: sorted(c for c, l in CLIP_LABEL.items() if l == cls)
    for cls in range(N_CLASSES)
}

ALL_CLIPS: List[int] = sorted(CLIP_LABEL)

N_LOCO_ROUNDS = 12          # = len(CLIPS_BY_EMOTION[happy])
N_NEUTRAL_CLIPS = 8         # the asymmetry that forces the cycling in D2

# ---------------------------------------------------------------- architecture
# Section V-A of the paper.  L_a = 2 adaptive blocks + L_m = 1 mixture block.
V_VIEWS = 5
NUM_HEADS = 4
DEPTH = 3
MIXFFN_START = 2
MLP_RATIO = 4.0

#: Subjects held out of training for inner-validation on cross-subject cells.
#: The official model.py defaults to num_domains=19, implying the authors trained
#: on all 19 non-test subjects with no validation split at all -- so this costs us
#: 3 subjects they had.  Exposed as --n-val-subjects to make that testable.
N_VAL_SUBJECTS = 3

#: Eye feature dimension groups, from Table II converted to a 0-indexed slice.
#: Dims 1-12 (pupil diameter L/R: DE in 4 bands, mean, std) are the ONLY eye
#: features touched by the PCA luminance correction, which is fitted per clip
#: across *all* subjects including the held-out one -- so they are the ones
#: carrying the cross-subject leak of papers/2025-seedvii-maet.md section VI-4.
#: Dims 13-33 are fixation, dispersion, saccade and blink statistics computed
#: per subject from their own tracker, with no cross-subject pooling.
EYE_PUPIL_SLICE = (0, 12)
EYE_DIM_GROUPS = ("all", "pupil", "nopupil")

# ---------------------------------------------------------------- HP grid
# Paper publishes ranges only, never selected values.  Per spec section 5 we run
# the whole grid and report mean +/- std across it -- never the max.  Prompt
# length is excluded: Section V-A restricts prompt tuning to Section V-B, so it
# plays no part in any cross-subject number.
EMBED_DIMS = (32, 64)
LEARNING_RATES = (3e-5, 1e-4, 3e-4)
WEIGHT_DECAYS = (1e-4, 1e-2, 1e-1)


#: Wider search, APPENDED after the paper's 18 so positions 0-17 keep their
#: meaning and every job_id already on disk stands.
EMBED_DIMS_WIDE = (128,)
LEARNING_RATES_WIDE = (1e-3,)
HP_GRIDS = ("paper", "wide")


def hp_grid(name: str = "paper") -> List[Dict[str, float]]:
    """The paper's 18 configurations, in a deterministic order.

    ``wide`` appends 18 more -- width 128 across the paper's rates and decays,
    then a 1e-3 rate across all three widths. Appended, never inserted: a job
    id carries hp_key(grid[hp_pos]), so inserting would rename every later
    position and orphan the rows already on disk.
    """
    base = [
        {"embed_dim": d, "lr": lr, "weight_decay": wd}
        for d, lr, wd in itertools.product(EMBED_DIMS, LEARNING_RATES, WEIGHT_DECAYS)
    ]
    if name == "paper":
        return base
    if name != "wide":
        raise ValueError(f"unknown hp grid {name!r}: choose from {', '.join(HP_GRIDS)}")
    wide = [
        {"embed_dim": d, "lr": lr, "weight_decay": wd}
        for d, lr, wd in itertools.product(EMBED_DIMS_WIDE, LEARNING_RATES, WEIGHT_DECAYS)
    ] + [
        {"embed_dim": d, "lr": lr, "weight_decay": wd}
        for d, lr, wd in itertools.product(EMBED_DIMS + EMBED_DIMS_WIDE,
                                           LEARNING_RATES_WIDE, WEIGHT_DECAYS)
    ]
    return base + wide


def hp_key(hp: Dict[str, float]) -> str:
    return f"d{hp['embed_dim']}_lr{hp['lr']:g}_wd{hp['weight_decay']:g}"


# ---------------------------------------------------------------- training
BATCH_SIZE_CROSS = 256      # Section V-A, cross-subject
BATCH_SIZE_WITHIN = 64      # Section V-A, subject-dependent
MAX_EPOCHS = 200
PATIENCE = 25
WARMUP_EPOCHS = 10
GRAD_CLIP = 1.0

#: In-fold distillation (an optional training mode, off by default).
#: Fixed before any run, not swept: choosing among swept values across several
#: arms is another way to get lucky.
DISTILL_TEMP = 4.0
DISTILL_WEIGHT = 1.0
#: The eye teacher is the 45.71 % recipe: MAET + eye + modality dropout 0.3.
TEACHER_MODALITY_DROPOUT = 0.3

#: Label-free subject alignment (CORAL). ``coral`` whitens every (subject,
#: session) group by its own covariance and recolours it with the training
#: pool's, so all recordings are read in one geometry. It uses no labels --
#: exactly the justification ``per_session`` already carries -- and it is the
#: only knob here that touches the correlation BETWEEN the 310 dimensions;
#: z-scoring only ever touched them one at a time.
ALIGN_KINDS: Tuple[str, ...] = ("none", "coral")
#: Fixed before any run, not swept: a 310x310 covariance from ~1,000 windows is
#: ill-conditioned without it. Same value as the covariance kill-test uses.
ALIGN_SHRINKAGE = 0.1

#: SD-MAET (an optional training mode, off by default). Fixed before
#: any run, like the distillation constants.
SD_PROTO_WEIGHT = 1.0      # cross-video prototype term on the emotion branch
SD_PROTO_TEMP = 0.1
SD_STIM_WEIGHT = 1.0       # video-identity term on the video branch
SD_ORTH_WEIGHT = 1.0       # cross-correlation between the two branches

# `T` for the DANN lambda ramp and the ELS gamma anneal.  Both schedules are
# functions of the total step count, which early stopping makes indeterminate.
# We define T from MAX_EPOCHS (the planned horizon) and state it, rather than
# letting it silently depend on when a run happens to stop.
SCHEDULE_HORIZON = "max_epochs"

# ---------------------------------------------------------------- protocol
#: The five cells of the 2x2 (+ the train-size control).  See addendum D3.
CELLS: Tuple[str, ...] = ("S1", "S2", "S3", "S3p", "S4", "S5", "S2p")

CELL_DOC = {
    "S1": "within-subject, random sample split over the SAME clips (leakage upper bound)",
    "S2": "within-subject, clip-disjoint            (paper's subject-dependent, 58.11%)",
    "S3": "LOSO, all 80 clips both sides            (paper's cross-subject,     40.90%)",
    "S3p": "LOSO, 73 train clips, test clips SEEN     (train-size control for S4)",
    "S4": "LOSO, 73 train clips, test clips UNSEEN   (subject- AND stimulus-independent)",
    "S5": "POOLED, clip-disjoint, NO subject held out (hypothesis test -- see below)",
    "S2p": "within-subject, the PAPER's 4-fold block CV (Table III, 58.11%)",
}

#: S5 is not part of the 2x2.  It exists to test one specific hypothesis about
#: what the paper's 40.90 % actually measured: that the split is by *stimulus*
#: only, with all 20 subjects -- including the test subject's own other clips --
#: in the training set.  It is deliberately NOT a cross-subject cell, and its
#: accuracy must never be quoted as one.
#:
#: The arithmetic that motivates it: honest LOSO MAET is ~29.6 % and the paper's
#: subject-dependent number is 58.11 %.  A protocol holding out stimulus but not
#: subject sits between them, and 40.90 % is almost exactly the midpoint.  If S5
#: lands near 40.90 %, the published "cross-subject" number is not cross-subject.
#:
#: Note every fold within one round shares an identical training set and differs
#: only in which subject is tested, so the 20 folds of a round train 20 identical
#: models.  That redundancy is deliberate: it preserves the per-subject accuracy
#: breakdown the paper reports a standard deviation over.  Use --rounds to keep
#: the cost down; rounds are a genuine prefix.
S5_IS_NOT_CROSS_SUBJECT = True

#: ``per_session`` is the third unstated choice, in the same class as the three
#: already resolved from evidence.  SEED-VII records each subject over **four
#: sessions on different days**, so ``per_subject`` z-scores across four separate
#: cap placements, impedance states and electrode drifts pooled together, leaving
#: day-to-day drift in the features.  Per-session z-scoring is standard practice
#: in the SEED literature and is label-free, so it carries exactly the same
#: justification ``per_subject`` already has.
#: ``per_session_trainclips``: the same per-(subject,
#: session) statistics, fitted only on windows of the fold's training clips, so
#: no window of a withheld clip reaches any statistic. With every clip a
#: training clip it equals ``per_session``.
#: Window selection by position within each clip, as
#: ``"<train>:<test>"``. ``all`` keeps every window; ``last7`` the last 7 of
#: each clip; ``spread7`` 7 spread evenly over the clip. A clip with fewer than
#: 7 windows keeps all of them. Validation follows the training rule.
WINDOW_RULES: Tuple[str, ...] = ("all", "last7", "spread7")
WINDOW_SELECTS: Tuple[str, ...] = ("all:all", "all:last7", "last7:last7",
                                   "spread7:last7")
#: ``per_session_selected``: per-(subject, session) statistics
#: over the windows the window rule keeps, for every subject, so the scaler
#: sees what a cropped signal would give it. Needs one rule for training and
#: test (e.g. ``last7:last7``).
NORMALIZERS: Tuple[str, ...] = ("fit_train", "per_subject", "per_session",
                                "per_session_trainclips", "per_session_selected")

# Methods that get the full 8-way sweep on S3 (claim C0) vs the 3 that get the
# 12-round stimulus sweep (addendum D4, option (a)).
SWEEP_METHODS: Tuple[str, ...] = ("transformer", "gcnca", "maet_at")
