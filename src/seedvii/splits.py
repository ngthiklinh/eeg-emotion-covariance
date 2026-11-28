"""Fold construction for the 2x2 protocol (addendum D2 + D3).

    +---------------+------------------------+--------------------------+
    |               |   stimulus seen        |   stimulus unseen        |
    +---------------+------------------------+--------------------------+
    | subject seen  | S1  random sample split| S2  clip-disjoint        |
    | subject unseen| S3  LOSO / S3p control | S4  LOSO + clip held out |
    +---------------+------------------------+--------------------------+

Leave-one-clip-out rounds
-------------------------
Each round holds out **one clip per emotion** so that every test set carries all
seven classes.  The six basic emotions have 12 clips each, neutral has 8, so
neutral is cycled: a seeded permutation is concatenated with itself and the
first 12 entries are taken.  Four neutral clips therefore appear in two rounds
per seed, and *which* four is seed-dependent -- run 3-5 seeds and every neutral
clip gets near-equal test exposure.

Clip order within every emotion is also permuted per seed.  With a fixed
ascending order, round 0 would hold out clips 1, 3, 4, 5 -- four adjacent trials
from the opening of session 1.  Nothing in the model input encodes trial
position, so this is not a leakage channel, but it does make rounds
non-exchangeable with respect to any within-session drift.  Permuting removes
that.  Consequence: **a round index has no meaning across seeds.**  Aggregate
per-clip results by ``clip_id``, and pair S3p against S4 only within one seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import (ALL_CLIPS, CLIPS_BY_EMOTION, N_CLASSES, N_LOCO_ROUNDS,
                     N_VAL_SUBJECTS, SESSION_RANGES)
from .data import Dataset
from .datasets import SEEDVII, DatasetSpec


# --------------------------------------------------------------------------- #
#  Round construction
# --------------------------------------------------------------------------- #

def loco_rounds(seed: int = 0, n_rounds: Optional[int] = None,
                spec: DatasetSpec = SEEDVII) -> List[List[int]]:
    """Return ``n_rounds`` lists of 7 held-out clip ids, one per emotion.

    ``n_rounds < N_LOCO_ROUNDS`` is addendum D4 option (c): a cheaper screen on
    the stimulus axis, 3x fewer outer runs at 4 rounds.  The full 12-round
    schedule is always constructed and then truncated, so the RNG draws do not
    depend on ``n_rounds`` and a reduced run is a genuine *prefix* of the full
    one -- the cheap rows stay valid when the full sweep is finished later.
    """
    full = spec.n_rounds                       # SEED-VII: 12 == N_LOCO_ROUNDS
    n_rounds = full if n_rounds is None else n_rounds
    if not 1 <= n_rounds <= full:
        raise ValueError(f"n_rounds must be 1..{full}, got {n_rounds}")
    rng = np.random.default_rng(1_000_003 + seed)
    k = spec.n_classes

    order: Dict[int, List[int]] = {}
    for cls in range(k):
        clips = list(spec.clips_by_class[cls])
        perm = list(rng.permutation(clips))
        while len(perm) < full:                # neutral: 8 -> 16, truncated below
            perm += list(rng.permutation(clips))
        # int(), not np.int64: these ids reach the result row via Fold.test_clips
        # for S2 and S4, and np.int64 is not JSON serialisable.
        # A class LARGER than `full` (FACED neutral, 4 > 3) is truncated: each
        # seed tests `full` of its clips, which ones depending on the seed.
        order[cls] = [int(c) for c in perm[:full]]

    rounds = [[order[cls][r] for cls in range(k)] for r in range(full)]
    for held in rounds:
        assert len(held) == k
        assert len(set(held)) == k, f"a round must hold out {k} distinct clips"
    return rounds[:n_rounds]


def paper_sd_folds(n_folds: int = 4) -> List[List[int]]:
    """The "four folds of Fig. 1" of the paper's subject-dependent protocol.

    Each session presents its 20 clips as four consecutive blocks of five
    emotions, so block ``k`` pooled across the four sessions is 20 clips that
    between them cover all seven classes.  Fully deterministic: no seed, no
    permutation, unlike the leave-one-clip-out rounds used by S2/S3p/S4.

    Section V-B: "merge all four sessions per subject, split into the four folds
    of Fig. 1, 4-fold CV, average.  A separate model per subject."
    """
    if not 1 <= n_folds <= 4:
        raise ValueError(f"n_folds must be 1..4, got {n_folds}")
    out: List[List[int]] = []
    for k in range(n_folds):
        clips: List[int] = []
        for rng in SESSION_RANGES:
            clips.extend(int(c) for c in rng[5 * k: 5 * k + 5])
        out.append(sorted(clips))
    return out


def neutral_exposure(seed: int = 0, n_rounds: int = N_LOCO_ROUNDS) -> Dict[int, int]:
    """How many rounds each neutral clip is tested in, for the footnote."""
    counts: Dict[int, int] = {c: 0 for c in CLIPS_BY_EMOTION[0]}
    for held in loco_rounds(seed, n_rounds):
        counts[held[0]] += 1
    return counts


def _pick_seen_test_clips(train_clips: Sequence[int], seed: int, round_idx: int,
                          spec: DatasetSpec = SEEDVII) -> List[int]:
    """One clip per emotion drawn from ``train_clips`` -- the S3p test set.

    Matching the *size* of the S4 test set matters: comparing 7 clips against 73
    would leave S3p and S4 differing in test-set variance as well as in stimulus
    overlap, and the endpoint is supposed to isolate the latter.
    """
    rng = np.random.default_rng(7_000_003 + 101 * seed + round_idx)
    train_set = set(train_clips)
    picked = []
    for cls in range(spec.n_classes):
        cands = [c for c in spec.clips_by_class[cls] if c in train_set]
        assert cands, f"no training clip left for class {cls}"
        picked.append(int(rng.choice(cands)))
    return picked


# --------------------------------------------------------------------------- #
#  Fold
# --------------------------------------------------------------------------- #

@dataclass
class Fold:
    """One trainable unit.  ``test_idx`` is never handed to the trainer."""
    cell: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    test_subject: int
    round_idx: Optional[int] = None
    train_clips: List[int] = field(default_factory=list)
    test_clips: List[int] = field(default_factory=list)
    train_subjects: List[int] = field(default_factory=list)
    val_subjects: List[int] = field(default_factory=list)

    @property
    def key(self) -> str:
        r = "-" if self.round_idx is None else f"r{self.round_idx:02d}"
        return f"{self.cell}_s{self.test_subject:02d}_{r}"

    def sizes(self) -> Dict[str, int]:
        return {"train": int(len(self.train_idx)),
                "val": int(len(self.val_idx)),
                "test": int(len(self.test_idx))}

    def check(self, ds: Dataset) -> None:
        """Disjointness invariants.  Cheap; run them every time."""
        tr, va, te = set(self.train_idx.tolist()), set(self.val_idx.tolist()), set(self.test_idx.tolist())
        assert not (tr & te), f"{self.key}: train/test sample overlap"
        assert not (va & te), f"{self.key}: val/test sample overlap"
        assert not (tr & va), f"{self.key}: train/val sample overlap"
        assert len(te) > 0 and len(tr) > 0, f"{self.key}: empty train or test split"
        # An empty validation set is legitimate only when it was asked for:
        # n_val_subjects=0 is the paper's own protocol (section V-C trains on all
        # 19 other subjects and holds nothing back), and then there is nothing to
        # early-stop or checkpoint on.
        if self.val_subjects or self.cell in ("S1", "S2"):
            assert len(va) > 0, f"{self.key}: empty validation split"

        if self.cell in ("S3", "S3p", "S4"):
            trs = set(ds.subject[self.train_idx].tolist()) | set(ds.subject[self.val_idx].tolist())
            assert self.test_subject not in trs, f"{self.key}: test subject leaked into train/val"

        if self.cell == "S5":
            # S5's defining property is the OPPOSITE of the cells above: the test
            # subject's own other clips must be in training. Assert it positively,
            # or a construction bug would silently turn S5 into S4 and the whole
            # hypothesis test would answer the wrong question.
            trs = set(ds.subject[self.train_idx].tolist())
            assert self.test_subject in trs, \
                f"{self.key}: S5 requires the test subject IN train; this is S4"
            assert len(trs) == len(ds.subject_ids), \
                f"{self.key}: S5 pools every subject; got {len(trs)}"

        if self.cell in ("S2", "S4", "S5", "S2p"):
            trc = set(ds.clip_id[self.train_idx].tolist()) | set(ds.clip_id[self.val_idx].tolist())
            tec = set(ds.clip_id[self.test_idx].tolist())
            assert not (trc & tec), f"{self.key}: clip overlap in a stimulus-held-out cell"

        # Every fold must be able to express every class.
        n = ds.spec.n_classes
        assert len(np.unique(ds.y[self.test_idx])) == n, \
            f"{self.key}: test set does not contain all {n} classes"


# --------------------------------------------------------------------------- #
#  Cell generators
# --------------------------------------------------------------------------- #

def _inner_val_subjects(train_subjects: Sequence[int], seed: int,
                        test_subject: int, n_val: int) -> List[int]:
    rng = np.random.default_rng(3_000_017 + 1009 * seed + test_subject)
    return sorted(rng.choice(np.asarray(train_subjects), size=n_val, replace=False).tolist())


def _stratified_sample_split(y: np.ndarray, idx: np.ndarray, frac: float,
                             seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split ``idx`` into (rest, held) keeping class proportions."""
    rng = np.random.default_rng(5_000_011 + seed)
    held = []
    for cls in np.unique(y[idx]):
        pool = idx[y[idx] == cls]
        k = max(1, int(round(frac * len(pool))))
        held.append(rng.choice(pool, size=min(k, len(pool) - 1), replace=False))
    held_arr = np.sort(np.concatenate(held))
    rest = np.setdiff1d(idx, held_arr, assume_unique=False)
    return rest, held_arr


def build_folds(ds: Dataset, cell: str, seed: int = 0, *,
                n_val_subjects: int = N_VAL_SUBJECTS, n_val_clips_per_class: int = 1,
                val_frac: float = 0.15, s1_folds: int = 4,
                n_rounds: Optional[int] = None) -> List[Fold]:
    """Enumerate every fold of one cell.  ``n_rounds=None``: the dataset's own."""
    if cell not in ("S1", "S2", "S3", "S3p", "S4", "S5", "S2p"):
        raise ValueError(f"unknown cell {cell!r}")
    spec = ds.spec
    if spec is not SEEDVII and cell not in ("S3", "S3p", "S4"):
        raise ValueError(f"{spec.name}: only S3, S3p and S4 are defined off SEED-VII, "
                         f"got {cell}")

    all_idx = np.arange(len(ds))
    subjects = list(ds.subject_ids)
    folds: List[Fold] = []

    # ---------------------------------------------------------------- S3
    if cell == "S3":
        for s in subjects:
            others = [x for x in subjects if x != s]
            val_subs = _inner_val_subjects(others, seed, s, n_val_subjects)
            tr_subs = [x for x in others if x not in val_subs]
            folds.append(Fold(
                cell=cell,
                train_idx=all_idx[ds.mask(subjects=tr_subs)],
                val_idx=all_idx[ds.mask(subjects=val_subs)],
                test_idx=all_idx[ds.mask(subjects=[s])],
                test_subject=s,
                train_clips=list(spec.all_clips), test_clips=list(spec.all_clips),
                train_subjects=tr_subs, val_subjects=val_subs,
            ))
        return folds

    # ---------------------------------------------------------------- S3p / S4
    if cell in ("S3p", "S4"):
        rounds = loco_rounds(seed, n_rounds, spec)
        for r, held in enumerate(rounds):
            train_clips = [c for c in spec.all_clips if c not in set(held)]
            test_clips = (_pick_seen_test_clips(train_clips, seed, r, spec)
                          if cell == "S3p" else held)
            for s in subjects:
                others = [x for x in subjects if x != s]
                val_subs = _inner_val_subjects(others, seed, s, n_val_subjects)
                tr_subs = [x for x in others if x not in val_subs]
                folds.append(Fold(
                    cell=cell,
                    train_idx=all_idx[ds.mask(subjects=tr_subs, clips=train_clips)],
                    val_idx=all_idx[ds.mask(subjects=val_subs, clips=train_clips)],
                    test_idx=all_idx[ds.mask(subjects=[s], clips=test_clips)],
                    test_subject=s, round_idx=r,
                    train_clips=train_clips, test_clips=list(test_clips),
                    train_subjects=tr_subs, val_subjects=val_subs,
                ))
        return folds

    # ---------------------------------------------------------------- S2
    if cell == "S2":
        rounds = loco_rounds(seed, n_rounds)
        for r, held in enumerate(rounds):
            pool = [c for c in ALL_CLIPS if c not in set(held)]
            rng = np.random.default_rng(9_000_011 + 131 * seed + r)
            val_clips: List[int] = []
            for cls in range(N_CLASSES):
                cands = [c for c in CLIPS_BY_EMOTION[cls] if c in set(pool)]
                val_clips += rng.choice(np.asarray(cands), size=n_val_clips_per_class,
                                        replace=False).tolist()
            train_clips = [c for c in pool if c not in set(val_clips)]
            for s in subjects:
                folds.append(Fold(
                    cell=cell,
                    train_idx=all_idx[ds.mask(subjects=[s], clips=train_clips)],
                    val_idx=all_idx[ds.mask(subjects=[s], clips=val_clips)],
                    test_idx=all_idx[ds.mask(subjects=[s], clips=held)],
                    test_subject=s, round_idx=r,
                    train_clips=train_clips, test_clips=list(held),
                    train_subjects=[s], val_subjects=[s],
                ))
        return folds

    # ---------------------------------------------------------------- S5
    # Pooled, clip-disjoint, NO subject held out.  Same round schedule and same
    # validation-clip draw as S2, so the two differ in exactly one thing: who is
    # in the training set.  S2 trains on the test subject alone; S5 trains on all
    # 20, the test subject included.  That single contrast is the hypothesis.
    if cell == "S5":
        rounds = loco_rounds(seed, n_rounds)
        for r, held in enumerate(rounds):
            pool = [c for c in ALL_CLIPS if c not in set(held)]
            # Identical RNG stream to S2 so the clip partition is the same and the
            # comparison is not confounded by a different validation draw.
            rng = np.random.default_rng(9_000_011 + 131 * seed + r)
            val_clips: List[int] = []
            for cls in range(N_CLASSES):
                cands = [c for c in CLIPS_BY_EMOTION[cls] if c in set(pool)]
                val_clips += rng.choice(np.asarray(cands), size=n_val_clips_per_class,
                                        replace=False).tolist()
            train_clips = [c for c in pool if c not in set(val_clips)]
            # One training set per round, shared by all 20 folds; only test_idx
            # varies.  Built once here rather than per subject.
            tr_idx = all_idx[ds.mask(clips=train_clips)]
            va_idx = all_idx[ds.mask(clips=val_clips)]
            for s in subjects:
                folds.append(Fold(
                    cell=cell,
                    train_idx=tr_idx,
                    val_idx=va_idx,
                    test_idx=all_idx[ds.mask(subjects=[s], clips=held)],
                    test_subject=s, round_idx=r,
                    train_clips=train_clips, test_clips=list(held),
                    train_subjects=list(subjects), val_subjects=list(subjects),
                ))
        return folds

    # ---------------------------------------------------------------- S2p
    # The paper's own subject-dependent protocol.  Differs from S2 in three ways,
    # each of which we measured KNN to be sensitive to: the fold partition is the
    # Fig. 1 block structure rather than leave-one-clip-per-emotion-out, training
    # uses 60 clips rather than 66, and there is NO validation split -- so this
    # cell requires --select-metric final.
    if cell == "S2p":
        for k, test_clips in enumerate(paper_sd_folds()):
            train_clips = [c for c in ALL_CLIPS if c not in set(test_clips)]
            for s in subjects:
                folds.append(Fold(
                    cell=cell,
                    train_idx=all_idx[ds.mask(subjects=[s], clips=train_clips)],
                    val_idx=np.empty(0, dtype=np.int64),
                    test_idx=all_idx[ds.mask(subjects=[s], clips=test_clips)],
                    test_subject=s, round_idx=k,
                    train_clips=train_clips, test_clips=list(test_clips),
                    train_subjects=[s], val_subjects=[],
                ))
        return folds

    # ---------------------------------------------------------------- S1
    # Random sample split over the SAME clips.  This is the leakage upper bound,
    # not a result: train and test draw from the same clip of the same subject.
    for s in subjects:
        sub_idx = all_idx[ds.mask(subjects=[s])]
        rng = np.random.default_rng(11_000_003 + 17 * seed + s)
        perm = rng.permutation(sub_idx)
        chunks = np.array_split(perm, s1_folds)
        for f in range(s1_folds):
            test_idx = np.sort(chunks[f])
            rest = np.sort(np.concatenate([chunks[i] for i in range(s1_folds) if i != f]))
            tr, va = _stratified_sample_split(ds.y, rest, val_frac, seed * 100 + s * 10 + f)
            folds.append(Fold(
                cell=cell, train_idx=tr, val_idx=va, test_idx=test_idx,
                test_subject=s, round_idx=f,
                train_clips=list(ALL_CLIPS), test_clips=list(ALL_CLIPS),
                train_subjects=[s], val_subjects=[s],
            ))
    return folds


def describe_cell(ds: Dataset, cell: str, seed: int = 0) -> str:
    folds = build_folds(ds, cell, seed)
    for f in folds:
        f.check(ds)
    sizes = np.array([[*f.sizes().values()] for f in folds])
    return (f"{cell}: {len(folds)} folds | "
            f"train {sizes[:, 0].min()}-{sizes[:, 0].max()} | "
            f"val {sizes[:, 1].min()}-{sizes[:, 1].max()} | "
            f"test {sizes[:, 2].min()}-{sizes[:, 2].max()}")
