"""Everything that differs between datasets, in one place.

SEED-VII is the default everywhere and its spec is built from config.py's own
tables, so nothing SEED-VII computes can move. A new dataset is a clip table
plus a few counts; the loader, the folds, the metrics and the runner read them
from here instead of from module constants.

Sources of the two clip tables are recorded in docs/port/DATA_FACTS.md:
FACED from its own Stimuli_info.xlsx, EmoEEG-MC from its README's
"Guide for labels" (the reordered trial sequence).
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .config import CLIP_LABEL, CLIP_SESSION, INV_EMOTION_MAP, N_SUBJECTS

_TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clip_tables")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    clip_label: Dict[int, int] = field(hash=False, compare=False)
    class_names: Tuple[str, ...] = ()
    has_eye: bool = False
    n_subjects: int = 0
    clip_session: Optional[Dict[int, int]] = field(default=None, hash=False, compare=False)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def chance(self) -> float:
        return 1.0 / self.n_classes

    @property
    def all_clips(self) -> List[int]:
        return sorted(self.clip_label)

    @property
    def clips_by_class(self) -> Dict[int, List[int]]:
        return {k: sorted(c for c, l in self.clip_label.items() if l == k)
                for k in range(self.n_classes)}

    @property
    def n_rounds(self) -> int:
        """The most common class size. SEED-VII: 12 (neutral's 8 is cycled).
        FACED: 3 (neutral's 4 is truncated). EmoEEG-MC: 3."""
        sizes = Counter(len(v) for v in self.clips_by_class.values())
        return sizes.most_common(1)[0][0]

    def session_of(self, clip: int) -> int:
        return 0 if self.clip_session is None else self.clip_session[clip]


def _read_table(name: str) -> Tuple[Dict[int, int], Tuple[str, ...]]:
    """``clip_id, class, class_name[, ...]``; columns past the third are notes."""
    labels: Dict[int, int] = {}
    names: Dict[int, str] = {}
    with open(os.path.join(_TABLES, f"{name}.tsv")) as fh:
        next(fh)
        for line in fh:
            if not line.strip():
                continue
            clip, cls, cname = line.rstrip("\n").split("\t")[:3]
            if int(clip) in labels:
                raise ValueError(f"{name}.tsv: clip {clip} listed twice")
            labels[int(clip)] = int(cls)
            if names.setdefault(int(cls), cname) != cname:
                raise ValueError(f"{name}.tsv: class {cls} named both "
                                 f"{names[int(cls)]} and {cname}")
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"{name}.tsv: class indices must be 0..K-1, got {sorted(names)}")
    return labels, tuple(names[k] for k in range(len(names)))


SEEDVII = DatasetSpec("seedvii", dict(CLIP_LABEL),
                      tuple(INV_EMOTION_MAP[k] for k in range(len(INV_EMOTION_MAP))),
                      has_eye=True, n_subjects=N_SUBJECTS, clip_session=dict(CLIP_SESSION))
_f_lab, _f_names = _read_table("faced")
FACED = DatasetSpec("faced", _f_lab, _f_names, has_eye=False, n_subjects=123)
_e_lab, _e_names = _read_table("emoeegmc")
EMOEEGMC = DatasetSpec("emoeegmc", _e_lab, _e_names, has_eye=False, n_subjects=60)

DATASETS: Tuple[str, ...] = ("seedvii", "faced", "emoeegmc")
_BY_NAME = {s.name: s for s in (SEEDVII, FACED, EMOEEGMC)}


def get_spec(name: str) -> DatasetSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}: choose from {', '.join(DATASETS)}") from None
