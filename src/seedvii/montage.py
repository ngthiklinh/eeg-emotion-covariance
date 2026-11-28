"""Where the 62 electrodes actually are.

Until now nothing in this harness knew that channel 12 sits next to channel 13
or on the opposite side of the head.  The Vaswani encoder tokenises by channel
and adds a sinusoidal index, which distinguishes tokens but encodes ORDER, not
scalp geometry -- its own docstring says so.  Every relational prior (RGNN's
distance adjacency, BiHDM's hemisphere difference) needs real coordinates.

The dataset ships ``channel_62_pos.locs`` in EEGLAB polar format:

    index   theta(deg)   radius   label
    1       -18          0.51111  FP1

``theta`` is the azimuth with 0 at the nose and negative to the left; ``radius``
is arc length from the vertex, normalised so 0.5 is the equator.  Positions are
read from that file rather than hard-coded here: a table copied into source is
a table that can silently disagree with the data it describes.
"""
from __future__ import annotations

import math
import re
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

N_CHAN = 62


class Electrode(NamedTuple):
    index: int          # 1-based, as written in the file
    theta: float        # degrees, 0 = nose, negative = left
    radius: float       # normalised arc length from vertex, 0.5 = equator
    label: str


def load_locs(path: str) -> List[Electrode]:
    """Parse an EEGLAB ``.locs`` file.  Order is the file's order."""
    out: List[Electrode] = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 4:
                raise ValueError(
                    f"{path}:{lineno}: expected 'index theta radius label', "
                    f"got {len(parts)} fields: {line.strip()!r}")
            idx, theta, radius, label = parts
            out.append(Electrode(int(idx), float(theta), float(radius), label))
    if not out:
        raise ValueError(f"{path}: no electrodes")
    if [e.index for e in out] != list(range(1, len(out) + 1)):
        raise ValueError(
            f"{path}: indices are not 1..{len(out)} in order. The feature "
            "vector's channel axis follows this file's order, so a gap or a "
            "reordering here silently mislabels every channel.")
    return out


def positions(locs: Sequence[Electrode]) -> np.ndarray:
    """``(n, 3)`` unit-sphere coordinates.

    The radius is arc length from the vertex, so the polar angle is
    ``phi = radius * pi`` -- radius 0.5 lands on the equator, as the format
    intends.  Projecting to a flat disc instead (the usual shortcut) would make
    frontal and occipital electrodes look closer than they are.
    """
    phi = np.array([e.radius * math.pi for e in locs])
    az = np.array([math.radians(e.theta) for e in locs])
    return np.stack([np.sin(phi) * np.cos(az),
                     np.sin(phi) * np.sin(az),
                     np.cos(phi)], axis=1)


def distances(pos: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance on the unit sphere, ``(n, n)``."""
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, 0.0)
    return d


def adjacency(pos: np.ndarray, delta: float = 0.06) -> np.ndarray:
    """RGNN's ``A_ij = min(1, delta / d_ij^2)``, with the diagonal set to 1.

    ``delta`` carries the units: distances here are on a unit sphere, so it is
    NOT the value RGNN publishes for its own coordinate scale. It is exposed
    so the calibration is a stated choice rather than a buried constant.
    """
    d = distances(pos)
    with np.errstate(divide="ignore"):
        a = np.minimum(1.0, delta / np.square(d))
    np.fill_diagonal(a, 1.0)
    return a


def hemisphere_pairs(locs: Sequence[Electrode]) -> Tuple[List[Tuple[int, int]], List[int]]:
    """``(pairs, midline)`` as 0-based indices into the channel axis.

    A pair is two electrodes whose labels differ only by an odd/even digit --
    the 10-20 convention where odd is left and even is right (FP1/FP2, C3/C4).
    Midline electrodes end in Z. Used for BiHDM-style L-R difference tokens.
    """
    by_label = {e.label.upper(): i for i, e in enumerate(locs)}
    pairs, midline, seen = [], [], set()
    for label, i in by_label.items():
        if label.endswith("Z"):
            midline.append(i)
            continue
        head, tail = label[:-1], label[-1]
        if not tail.isdigit():
            continue
        n = int(tail)
        if n % 2 == 0:
            continue                       # right side; picked up via its partner
        partner = f"{head}{n + 1}"
        j = by_label.get(partner)
        if j is not None and (i, j) not in seen:
            pairs.append((i, j))
            seen.add((i, j))
    return sorted(pairs), sorted(midline)


def attention_bias(locs: Sequence[Electrode], delta: float = 0.06,
                   n_prefix: int = 1) -> np.ndarray:
    """``(n + n_prefix, n + n_prefix)`` additive attention bias from geometry.

    The channel block is RGNN's ``min(1, delta / d^2)``.  The first
    ``n_prefix`` rows and columns -- the class token -- are zero: the class
    token has no scalp position, so giving it a geometric affinity to any
    electrode would be inventing one.  It attends and is attended purely on
    learned content, exactly as in the unbiased model.
    """
    a = adjacency(positions(locs), delta)
    n = a.shape[0] + n_prefix
    out = np.zeros((n, n), dtype=np.float32)
    out[n_prefix:, n_prefix:] = a
    return out


#: The nine global channel pairs RGNN adds to its adjacency (Zhong et al.,
#: TAFFC 2022, Fig. 2 and the sentence below it).  They are listed by label
#: rather than by index because the channel order is the montage file's, and an
#: index list would silently point at the wrong electrodes under any other
#: ordering.
RGNN_GLOBAL_PAIRS = (("FP1", "FP2"), ("AF3", "AF4"), ("F5", "F6"),
                     ("FC5", "FC6"), ("C5", "C6"), ("CP5", "CP6"),
                     ("P5", "P6"), ("PO5", "PO6"), ("O1", "O2"))


def global_pairs(locs: Sequence[Electrode],
                 pairs: Sequence[Tuple[str, str]] = RGNN_GLOBAL_PAIRS
                 ) -> List[Tuple[int, int]]:
    """RGNN's global pairs as 0-based indices into the channel axis.

    Every label must be present.  A missing one means the montage is not the
    62-channel placement the pairs were chosen for, and silently dropping it
    would build a different adjacency than the one being cited.
    """
    by_label = {e.label.upper(): i for i, e in enumerate(locs)}
    missing = [lab for p in pairs for lab in p if lab.upper() not in by_label]
    if missing:
        raise ValueError(
            f"montage lacks {', '.join(missing)}, which RGNN's global "
            f"connections name. This is not the 62-channel placement those "
            f"pairs were selected for.")
    return [(by_label[a.upper()], by_label[b.upper()]) for a, b in pairs]


def rgnn_adjacency(locs: Sequence[Electrode], delta: float = 0.06,
                   pairs: Sequence[Tuple[str, str]] = RGNN_GLOBAL_PAIRS
                   ) -> np.ndarray:
    """RGNN's initial adjacency: local ``min(1, delta/d^2)`` plus global pairs.

    The global entries are the local value minus one (their eq. 10), which
    makes them negative: the model is being told that these symmetric pairs
    carry *differential* information, not affinity.  The degree matrix must
    therefore be built from ``|A|``, which is what the model does.

    ``delta`` carries the units.  RGNN publishes ``delta = 5`` for its own
    coordinate scale, chosen so about 20 % of entries exceed 0.1; on the unit
    sphere this file uses, the same criterion lands elsewhere, so the value is
    a stated argument rather than a buried constant. ``scripts/calibrate_delta.py``
    reports the value meeting that criterion for a given montage file.
    """
    a = adjacency(positions(locs), delta)
    for i, j in global_pairs(locs, pairs):
        a[i, j] -= 1.0
        a[j, i] -= 1.0
    return a


def sparsity(a: np.ndarray, threshold: float = 0.1) -> float:
    """Fraction of entries whose magnitude exceeds ``threshold``.

    RGNN calibrates ``delta`` so that this is about 0.2, citing Achard and
    Bullmore's observation that networks near 20 % density maximise topological
    efficiency.
    """
    return float((np.abs(a) > threshold).mean())


#: The 62-electrode placement as a 9 x 9 grid, row by row from frontal to
#: occipital.  ``None`` is an empty cell.  This is the standard SEED placement
#: (the dataset's own Fig. 2 in Li et al. is drawn from it), written out by
#: label rather than derived from coordinates: a projection from 3-D positions
#: would put electrodes in cells no published figure shows, and the point of
#: this map is to be the published one.
SEED_GRID = (
    (None,  None,  None,  "FP1", "FPZ", "FP2", None,  None,  None),
    (None,  None,  None,  "AF3", None,  "AF4", None,  None,  None),
    ("F7",  "F5",  "F3",  "F1",  "FZ",  "F2",  "F4",  "F6",  "F8"),
    ("FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8"),
    ("T7",  "C5",  "C3",  "C1",  "CZ",  "C2",  "C4",  "C6",  "T8"),
    ("TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8"),
    ("P7",  "P5",  "P3",  "P1",  "PZ",  "P2",  "P4",  "P6",  "P8"),
    (None,  "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", None),
    (None,  None,  "CB1", "O1",  "OZ",  "O2",  "CB2", None,  None),
)


def grid_positions(locs: Sequence[Electrode],
                   grid: Sequence[Sequence[Optional[str]]] = SEED_GRID
                   ) -> List[Tuple[int, int]]:
    """``[(row, col)]`` for each channel, in the montage file's own order.

    Both directions are checked.  An electrode in the montage that the grid
    does not place would be dropped from every map silently; a label in the
    grid that the montage does not have would leave a hole where a figure shows
    a value.  Either means this is not the placement the grid was drawn for.
    """
    cell = {}
    for r, row in enumerate(grid):
        for c, label in enumerate(row):
            if label is None:
                continue
            if label.upper() in cell:
                raise ValueError(f"{label} appears twice in the grid")
            cell[label.upper()] = (r, c)
    have = {e.label.upper() for e in locs}
    missing = sorted(set(cell) - have)
    extra = sorted(have - set(cell))
    if missing or extra:
        raise ValueError(
            f"grid and montage disagree: the grid places {missing or 'nothing'} "
            f"that the montage lacks, and the montage has {extra or 'nothing'} "
            f"that the grid does not place. This is not the placement the grid "
            f"was drawn for.")
    return [cell[e.label.upper()] for e in locs]


def sparse_grid_positions(locs: Sequence[Electrode],
                          grid: Sequence[Sequence[Optional[str]]] = SEED_GRID,
                          pad: int = 1) -> Tuple[List[Tuple[int, int]], int, int]:
    """Li et al.'s sparse DE map: ``([(row, col)], height, width)``.

    Their construction, in their words: "all-zero rows and columns are added on
    alternate rows and columns. All-zero frames are also added on the four
    edges".  So a cell at ``(r, c)`` moves to ``(2r + pad, 2c + pad)`` and the
    map becomes ``2 * 9 + 2 = 20`` on a side --- the 20 x 20 the paper states.

    The paper calls the dense placement 8 x 9 while stating a 20 x 20 result;
    only a 9 x 9 dense grid gives 20 x 20 with a symmetric one-cell frame, and
    the placement it draws has nine rows.  That reading is recorded here rather
    than left to whoever reads the code next.

    No interpolation: the paper explicitly declines it, "to preserve sparsity
    and reduce unrelated noise".
    """
    cells = grid_positions(locs, grid)
    h = 2 * len(grid) + 2 * pad
    w = 2 * max(len(r) for r in grid) + 2 * pad
    return [(2 * r + pad, 2 * c + pad) for r, c in cells], h, w


#: Channel groups an artifact objection names. Ocular artifacts -- blinks and
#: saccades -- are largest over the prefrontal and frontal electrodes; muscle
#: artifacts from jaw and neck are largest over the lateral temporal ones. Both
#: are locked to the film rather than to the viewer, which is exactly what makes
#: them a threat to a cross-subject result on a shared stimulus set.
CHANNEL_GROUPS = {
    "frontal":  ("FP1", "FPZ", "FP2", "AF3", "AF4",
                 "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8"),
    "temporal": ("FT7", "FT8", "T7", "T8", "TP7", "TP8"),
}


def channel_indices(locs: Sequence[Electrode], labels: Sequence[str]) -> List[int]:
    """Indices of ``labels`` in the montage file's own order.

    Every label must be present: a group silently missing half its electrodes
    would make a channel-drop ablation look like it dropped them when it did
    not.
    """
    by_label = {e.label.upper(): i for i, e in enumerate(locs)}
    missing = [l for l in labels if l.upper() not in by_label]
    if missing:
        raise ValueError(f"montage lacks {', '.join(missing)}")
    return sorted(by_label[l.upper()] for l in labels)


def keep_channels(locs: Sequence[Electrode], drop: Sequence[str]) -> List[int]:
    """Indices to KEEP after dropping the named groups, in montage order."""
    gone = set()
    for name in drop:
        if name not in CHANNEL_GROUPS:
            raise ValueError(f"unknown channel group {name!r}: "
                             f"choose from {', '.join(sorted(CHANNEL_GROUPS))}")
        gone |= set(channel_indices(locs, CHANNEL_GROUPS[name]))
    return [i for i in range(len(locs)) if i not in gone]


def channel_names(path: str) -> List[str]:
    """Channel names in recording order: an EEGLAB ``.locs`` file, or a plain
    text list (commas, whitespace and quotes all accepted, as the EmoEEG-MC
    README prints it)."""
    if path.endswith(".locs"):
        return [e.label for e in load_locs(path)]
    with open(path) as fh:
        text = fh.read()
    names = [t.strip().strip("'\"") for t in text.replace(",", " ").split()]
    names = [n for n in names if n]
    if not names:
        raise ValueError(f"{path}: no channel names")
    return names


def select_channels(names: Sequence[str], wanted: Sequence[str]) -> List[int]:
    """Indices of ``wanted`` in ``names``, case-insensitive, in montage order.

    A name absent from the montage is an error, never a silent skip: a subset
    one channel short has a different width and a different meaning."""
    upper = [n.upper() for n in names]
    missing = [w for w in wanted if w.upper() not in upper]
    if missing:
        raise ValueError(f"channels not in the montage: {', '.join(missing)}")
    return sorted(upper.index(w.upper()) for w in wanted)


#: Amendment A2 (docs/port/PREREG.md): one naming rule for every montage. On
#: SEED-VII it gives exactly CHANNEL_GROUPS (tested).
_GROUP_RULES = {
    "frontal": re.compile(r"^(FP\w*|AF\w*|F(\d+|Z))$", re.IGNORECASE),
    "temporal": re.compile(r"^(FT\w*|T\d+|TP\w*)$", re.IGNORECASE),
}


def group_by_rule(names: Sequence[str], group: str) -> List[str]:
    """Names in ``group``, in montage order."""
    if group not in _GROUP_RULES:
        raise ValueError(f"unknown channel group {group!r}: "
                         f"choose from {', '.join(sorted(_GROUP_RULES))}")
    return [n for n in names if _GROUP_RULES[group].match(n)]
