"""scripts/dataset_profile.py (amendment A8, descriptive part)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import dataset_profile as DP  # noqa: E402


def test_effective_rank_of_identity_is_the_dimension():
    assert abs(DP.effective_rank(np.eye(5)) - 5) < 1e-9
    assert abs(DP.effective_rank(np.diag([1.0, 0, 0])) - 1) < 1e-9


def test_average_reference_removes_one_direction():
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((8, 8000))
    _, white = DP.profile_subject({"1": sig})
    _, car = DP.profile_subject({"1": sig - sig.mean(0)})
    assert all(w > 7.5 for w in white)
    assert all(c < 7.01 for c in car)


def test_windows_are_counted_per_clip():
    rng = np.random.default_rng(1)
    wins, _ = DP.profile_subject({"1": rng.standard_normal((4, 6000)),
                                  "2": rng.standard_normal((4, 1700))})
    assert wins == [7, 2]
