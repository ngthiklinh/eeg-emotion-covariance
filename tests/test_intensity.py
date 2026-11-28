"""Per-window emotional-evocation intensity.

The paper filters on this and every number in this project was computed
without it, because EEG_Features/*.mat does not carry the column -- it lives
only in prepared_release/sample_index.csv.

The hazard is alignment: the index is 0-based over subjects and clips while
this harness is 1-based, so a one-row shift would give every window its
neighbour's intensity and nothing would raise. These tests are mostly about
making that impossible.
"""
import numpy as np
import pytest

from seedvii.intensity import (align, intensity_vector, keep_mask, read_index)

HEADER = "subject_id,session_id,clip_id,trial_in_sess,emotion,win_idx,t_start,intensity,eeg_ptr,eye_ptr\n"


def _csv(tmp_path, rows, name="sample_index.csv"):
    p = tmp_path / name
    p.write_text(HEADER + "".join(
        f"{s},{s2},{c},{c},{e},{w},{4.0*w},{v},{i},{i}\n"
        for i, (s, s2, c, e, w, v) in enumerate(rows)))
    return str(p)


def test_reads_one_clip_in_window_order(tmp_path):
    path = _csv(tmp_path, [(0, 0, 0, 1, w, 0.1 * w) for w in range(4)])
    idx = read_index(path)
    assert list(idx) == [(1, 1)], "subject and clip must be shifted to 1-based"
    assert np.allclose(idx[(1, 1)], [0.0, 0.1, 0.2, 0.3])


def test_rows_out_of_order_are_still_read_in_window_order(tmp_path):
    path = _csv(tmp_path, [(0, 0, 0, 1, w, 0.1 * w) for w in (2, 0, 3, 1)])
    assert np.allclose(read_index(path)[(1, 1)], [0.0, 0.1, 0.2, 0.3])


def test_a_gap_in_win_idx_is_refused(tmp_path):
    """A missing window would silently shift every later intensity by one."""
    path = _csv(tmp_path, [(0, 0, 0, 1, w, 0.1) for w in (0, 1, 3)])
    with pytest.raises(ValueError, match="not 0..n-1|contiguous"):
        read_index(path)


def test_a_missing_column_is_refused(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("subject_id,clip_id,win_idx\n0,0,0\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_index(str(p))


def test_align_accepts_a_matching_index():
    idx = {(1, 1): np.zeros(5), (1, 2): np.zeros(3)}
    align(idx, {(1, 1): 5, (1, 2): 3})


def test_align_refuses_a_different_window_count():
    """The exact failure the guard exists for: right clips, wrong lengths."""
    idx = {(1, 1): np.zeros(5)}
    with pytest.raises(ValueError, match="different window count"):
        align(idx, {(1, 1): 6})


def test_align_refuses_a_missing_clip():
    with pytest.raises(ValueError, match="same .subject, clip. set"):
        align({(1, 1): np.zeros(5)}, {(1, 1): 5, (1, 2): 3})


def test_intensity_vector_follows_the_datasets_own_ordering():
    """Two clips of different lengths, in the order the loader emits them."""
    subject = np.array([1, 1, 1, 1, 1])
    clip = np.array([1, 1, 2, 2, 2])
    idx = {(1, 1): np.array([0.1, 0.2]), (1, 2): np.array([0.7, 0.8, 0.9])}
    assert np.allclose(intensity_vector(idx, subject, clip),
                       [0.1, 0.2, 0.7, 0.8, 0.9])


def test_intensity_vector_handles_a_subject_boundary():
    subject = np.array([1, 1, 2, 2])
    clip = np.array([1, 1, 1, 1])
    idx = {(1, 1): np.array([0.1, 0.2]), (2, 1): np.array([0.5, 0.6])}
    assert np.allclose(intensity_vector(idx, subject, clip), [0.1, 0.2, 0.5, 0.6])


def test_intensity_vector_refuses_a_length_mismatch():
    with pytest.raises(ValueError, match="windows"):
        intensity_vector({(1, 1): np.array([0.1])}, np.array([1, 1]), np.array([1, 1]))


def test_nan_is_dropped_by_any_threshold():
    """Neutral carries NaN -- 6,640 windows, exactly the neutral count. Any
    >= filter therefore removes the class and the task becomes 6-way."""
    v = np.array([np.nan, 0.0, 0.4, 0.6, np.nan])
    assert list(keep_mask(v, 0.5)) == [False, False, False, True, False]
    assert list(keep_mask(v, 0.0)) == [False, True, True, True, False]


def test_keep_mask_does_not_warn_on_nan():
    """A bare v >= t emits a RuntimeWarning per call; under -W error that is a
    crash in the middle of a sweep."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep_mask(np.array([np.nan, 0.9]), 0.5)


def test_keep_mask_returns_bool():
    assert keep_mask(np.array([0.9]), 0.5).dtype == np.bool_


# ------------------------------------------------------------- fold filtering

def test_filter_off_by_default_returns_the_folds_untouched():
    import numpy as np
    import torch

    from seedvii.train import TrainConfig, apply_intensity_filter

    class G:
        intensity = None

    tr, va, te = (torch.arange(10), torch.arange(10, 14), torch.arange(14, 20))
    a, b, c, kept = apply_intensity_filter(G(), TrainConfig(), tr, va, te)
    assert torch.equal(a, tr) and torch.equal(b, va) and torch.equal(c, te)
    assert kept == {"kept_train": 10, "kept_test": 6}


def test_scope_both_filters_the_test_set_too():
    """The paper's own procedure. It changes the task, which is why the row
    records the threshold."""
    import numpy as np
    import torch
    from dataclasses import replace

    from seedvii.train import TrainConfig, apply_intensity_filter

    class G:
        intensity = torch.tensor([0.9, 0.1, 0.9, 0.1, 0.9, 0.1])

    cfg = replace(TrainConfig(), min_intensity=0.5, intensity_scope="both")
    tr, va, te = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5])
    a, b, c, kept = apply_intensity_filter(G(), cfg, tr, va, te)
    assert a.tolist() == [0] and b.tolist() == [2] and c.tolist() == [4]
    assert kept == {"kept_train": 1, "kept_test": 1}


def test_scope_train_leaves_the_test_set_whole():
    """Same test windows as every unfiltered arm, so the comparison survives."""
    import torch
    from dataclasses import replace

    from seedvii.train import TrainConfig, apply_intensity_filter

    class G:
        intensity = torch.tensor([0.9, 0.1, 0.9, 0.1, 0.9, 0.1])

    cfg = replace(TrainConfig(), min_intensity=0.5, intensity_scope="train")
    tr, va, te = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5])
    a, b, c, kept = apply_intensity_filter(G(), cfg, tr, va, te)
    assert a.tolist() == [0] and b.tolist() == [2]
    assert c.tolist() == [4, 5], "the test set must not shrink under scope=train"
    assert kept == {"kept_test": 2, "kept_train": 1}


def test_nan_windows_are_dropped_by_the_filter():
    """Neutral is NaN. Under scope=both the class leaves the task entirely."""
    import torch
    from dataclasses import replace

    from seedvii.train import TrainConfig, apply_intensity_filter

    class G:
        intensity = torch.tensor([float("nan"), 0.9, float("nan"), 0.9])

    cfg = replace(TrainConfig(), min_intensity=0.1, intensity_scope="both")
    tr, va, te = torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([2, 3])
    a, _, c, _ = apply_intensity_filter(G(), cfg, tr, va, te)
    assert a.tolist() == [1] and c.tolist() == [3]


def test_an_emptied_split_raises_instead_of_training_on_nothing():
    import torch
    import pytest as _pt
    from dataclasses import replace

    from seedvii.train import TrainConfig, apply_intensity_filter

    class G:
        intensity = torch.tensor([0.1, 0.1])

    cfg = replace(TrainConfig(), min_intensity=0.9)
    with _pt.raises(RuntimeError, match="left a split empty"):
        apply_intensity_filter(G(), cfg, torch.tensor([0, 1]),
                               torch.tensor([0]), torch.tensor([1]))


def test_asking_to_filter_without_an_intensity_vector_raises():
    import torch
    import pytest as _pt
    from dataclasses import replace

    from seedvii.train import TrainConfig, apply_intensity_filter

    class G:
        intensity = None

    cfg = replace(TrainConfig(), min_intensity=0.5)
    with _pt.raises(RuntimeError, match="sample_index.csv"):
        apply_intensity_filter(G(), cfg, torch.tensor([0]), torch.tensor([0]),
                               torch.tensor([0]))


def test_the_job_id_records_threshold_and_scope():
    """Without it, a filtered run would resume over an unfiltered one."""
    from seedvii.runner import Job

    kw = dict(cell="S3", seed=0, method="maet", hp_pos=0, fold_pos=0,
              normalizer="per_session", modality="eeg")
    assert Job(**kw).id("f") != Job(**kw, min_intensity=0.5).id("f")
    assert Job(**kw, min_intensity=0.5).id("f").endswith("|mi0.5b")
    assert Job(**kw, min_intensity=0.5, intensity_scope="train").id("f").endswith("|mi0.5t")


def test_every_help_string_survives_argparse_formatting():
    """argparse %-formats help text, so a bare % in one raises 'badly formed
    help string' the moment --help or any parse runs -- which broke 13 tests
    at once. This asserts the whole parser, not just the flag that did it."""
    import io
    import contextlib

    from seedvii.runner import main

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        main(["--help"])
    out = buf.getvalue()
    assert "--min-intensity" in out and "--intensity-scope" in out
    assert "16.67%" in out, "the escaped %% must render as a single %"
