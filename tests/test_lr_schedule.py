"""The learning-rate schedule, which the paper never specifies.

Section V-A gives "AdamW" and "lr tuned in {3e-5, 1e-4, 3e-4}" and stops there.
No schedule, no warmup, no clipping.  We impose cosine decay with a 10-epoch
warmup, and that choice is not a detail: correcting its horizon (max_epochs
200 -> 50, so the cosine actually completed) was worth +6.3 pp, the largest single
jump measured from any change.  So the LR trajectory dominates this model and we
have no idea what theirs was.

The simplest reading of "AdamW, lr tuned in {...}" is a *constant* rate, which we
have never run.  It also removes a confound: with warmup fixed at 10 epochs, a
10-epoch budget is entirely warmup and a 25-epoch budget is 40 % warmup, so
sweeping the budget moves the warmup fraction with it.
"""

import pytest

from seedvii.runner import Job
from seedvii.train import lr_multiplier


def test_constant_schedule_never_changes_the_rate():
    for epoch in (0, 1, 7, 25, 49):
        assert lr_multiplier(epoch, "constant", warmup=0, total=50) == 1.0


def test_constant_schedule_still_honours_warmup_if_asked():
    """Constant-after-warmup is a distinct, legitimate setting; only the decay goes."""
    assert lr_multiplier(0, "constant", warmup=10, total=50) == pytest.approx(0.1)
    assert lr_multiplier(9, "constant", warmup=10, total=50) == pytest.approx(1.0)
    assert lr_multiplier(30, "constant", warmup=10, total=50) == pytest.approx(1.0)


def test_cosine_reaches_peak_at_the_end_of_warmup_then_decays():
    assert lr_multiplier(9, "cosine", warmup=10, total=50) == pytest.approx(1.0)
    mid = lr_multiplier(30, "cosine", warmup=10, total=50)
    end = lr_multiplier(49, "cosine", warmup=10, total=50)
    assert 0.0 <= end < mid < 1.0, (mid, end)


def test_zero_warmup_starts_at_full_rate():
    """warmup=0 previously divided by zero."""
    assert lr_multiplier(0, "cosine", warmup=0, total=50) == pytest.approx(1.0)
    assert lr_multiplier(0, "constant", warmup=0, total=50) == 1.0


def test_the_confound_this_exists_to_remove():
    """A 10-epoch budget with 10-epoch warmup is pure ramp: the rate peaks at the
    last epoch and never decays. Sweeping the budget therefore also sweeps the
    warmup fraction, which is why paper_e10 and paper_e25 cannot isolate either."""
    assert lr_multiplier(9, "cosine", warmup=10, total=10) == pytest.approx(1.0)
    ramp = [lr_multiplier(e, "cosine", warmup=10, total=10) for e in range(10)]
    assert ramp == sorted(ramp) and ramp[0] < ramp[-1], ramp


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError, match="lr_schedule"):
        lr_multiplier(0, "linear", warmup=0, total=50)


def test_job_id_unchanged_for_the_default_schedule():
    """Otherwise every row already on disk is orphaned."""
    jid = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg").id("k")
    assert jid.count("|") == 6, jid


def test_job_id_separates_schedules_and_warmups():
    base = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg")
    const = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", lr_schedule="constant")
    nowarm = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg", warmup_epochs=0)
    both = Job("S3", 0, 0, "maet", 0, "per_subject", "eeg",
               lr_schedule="constant", warmup_epochs=0)
    assert len({base.id("k"), const.id("k"), nowarm.id("k"), both.id("k")}) == 4
