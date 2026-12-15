"""the aligned whole-clip grid scores the crop's windows exactly."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import extract as ed  # noqa: E402

W = ed.WINDOW
N = int(round(30 * ed.FS))


def bounds(start, n_win):
    """(start_sample, end_sample) of each window of a grid starting at ``start``."""
    return [(start + i * W, start + (i + 1) * W) for i in range(n_win)]


@pytest.mark.parametrize("t", [N, N + 1, N + 399, N + 400, N + 401, N + 799,
                               10800, 12345, 35000, 70000])
def test_last_seven_windows_match_the_crop(t):
    sig = np.arange(t, dtype=np.float64)[None, :]
    crop = ed.last_seconds(sig, 30)
    crop_win = bounds(int(crop[0, 0]), crop.shape[1] // W)
    al = ed.align_last(sig, 30)
    al_win = bounds(int(al[0, 0]), al.shape[1] // W)
    assert len(crop_win) == 7
    assert al_win[-7:] == crop_win
    # and the aligned grid keeps the whole clip before them
    assert al[0, 0] < W


def test_short_clip_is_skipped():
    assert ed.align_last(np.zeros((2, N - 1)), 30) is None


def test_tags():
    assert ed.align_tag(30) == "g30" and ed.align_tag(0) == ""
    with pytest.raises(ValueError):
        ed.align_tag(2.5)
