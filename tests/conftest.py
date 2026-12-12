import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from seedvii.config import ALL_CLIPS, CLIP_LABEL, CLIP_SESSION, EEG_DIM, EYE_DIM  # noqa: E402
from seedvii.data import Dataset  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_ds() -> Dataset:
    """20 subjects x 80 clips with a variable, deterministic sample count per clip.

    Real SEED-VII clips run 13-87 samples; the variation is reproduced here
    because unequal fold sizes are a property the splits must survive, not an
    inconvenience to normalise away.
    """
    rng = np.random.default_rng(0)
    subjects = list(range(1, 21))
    sizes = {c: int(rng.integers(13, 40)) for c in ALL_CLIPS}

    Xe, Xy, y, clip, sess, subj = [], [], [], [], [], []
    for s in subjects:
        for c in ALL_CLIPS:
            t = sizes[c]
            Xe.append(rng.standard_normal((t, EEG_DIM), dtype=np.float32))
            Xy.append(rng.standard_normal((t, EYE_DIM), dtype=np.float32))
            y.append(np.full(t, CLIP_LABEL[c], dtype=np.int64))
            clip.append(np.full(t, c, dtype=np.int64))
            sess.append(np.full(t, CLIP_SESSION[c], dtype=np.int64))
            subj.append(np.full(t, s, dtype=np.int64))

    return Dataset(np.vstack(Xe), np.vstack(Xy), np.concatenate(y),
                   np.concatenate(clip), np.concatenate(sess),
                   np.concatenate(subj), subjects)
