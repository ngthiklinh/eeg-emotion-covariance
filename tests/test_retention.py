"""The retention ratio, and the reversal it exists to expose.

A raw gap in points punishes the stronger representation: it has more headroom
above chance, so at equal robustness it loses more points.  Normalising by each
subject's own headroom removes that, and on this study's numbers the two
instruments disagree in direction.  These tests pin the arithmetic and the
refusals, so a later edit cannot quietly turn the ratio back into a gap.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from read_gap import retention  # noqa: E402

FLOOR = 1.0 / 7.0


def test_unseen_equal_to_seen_retains_everything():
    rho, dropped = retention({1: 0.50}, {1: 0.50}, FLOOR)
    assert dropped == []
    assert rho[1] == pytest.approx(1.0)


def test_unseen_at_the_floor_retains_nothing():
    rho, _ = retention({1: 0.50}, {1: FLOOR}, FLOOR)
    assert rho[1] == pytest.approx(0.0)


def test_a_subject_at_or_below_the_floor_when_seen_is_dropped_not_clamped():
    """The denominator is zero or negative there, so the ratio has no value.

    Clamping would invent one.  The subject is reported as dropped instead.
    """
    rho, dropped = retention({1: FLOOR, 2: 0.10, 3: 0.50},
                             {1: 0.20, 2: 0.20, 3: 0.40}, FLOOR)
    assert dropped == [1, 2]
    assert list(rho) == [3]


def test_only_subjects_present_in_both_cells_are_used():
    rho, _ = retention({1: 0.5, 2: 0.5}, {2: 0.4, 3: 0.4}, FLOOR)
    assert list(rho) == [2]


def test_the_gap_and_the_ratio_disagree_in_direction():
    """The reason this metric is in the paper.

    ``strong`` scores higher when the stimulus was seen and loses MORE points
    when it is withheld, so the gap calls it the more stimulus-bound of the two.
    It nonetheless keeps a LARGER share of its own headroom, which is the
    question actually being asked.  If an edit ever makes these agree, the
    normalisation has been lost.
    """
    seen_strong, unseen_strong = {1: 0.60}, {1: 0.48}      # loses 12.0 pp
    seen_weak, unseen_weak = {1: 0.40}, {1: 0.32}          # loses  8.0 pp

    gap_strong = seen_strong[1] - unseen_strong[1]
    gap_weak = seen_weak[1] - unseen_weak[1]
    assert gap_strong > gap_weak                            # gap: strong looks worse

    rho_strong, _ = retention(seen_strong, unseen_strong, FLOOR)
    rho_weak, _ = retention(seen_weak, unseen_weak, FLOOR)
    assert rho_strong[1] > rho_weak[1]                      # ratio: strong is better


def test_the_floor_changes_the_number_but_is_reported_with_it():
    """A different floor gives a different ratio -- which is why it is printed.

    Chance and the majority-class rate are both defensible; a conclusion that
    survives only one of them is not a conclusion.
    """
    low, _ = retention({1: 0.60}, {1: 0.48}, FLOOR)
    high, _ = retention({1: 0.60}, {1: 0.48}, 0.30)
    assert low[1] != pytest.approx(high[1])
    assert high[1] < low[1]


def test_seen_exactly_at_chance_after_float32_rounding_is_dropped():
    # FACED subject 87 under covariance: 1/9 correct on seen clips, stored as
    # float32 (0.11111112), a hair above the float64 floor 100/9/100. Kept, it
    # divided by ~1e-8 and put the mean retention at 2.9 million per cent.
    import numpy as np
    seen = float(np.float32(1.0 / 9.0))
    rho, dropped = retention({87: seen, 1: 0.5}, {87: 0.14, 1: 0.3}, 100.0 / 9.0 / 100.0)
    assert dropped == [87]
    assert set(rho) == {1}
