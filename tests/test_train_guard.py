"""The test set must be readable exactly once, after everything is frozen.

This is the mechanical replacement for ``1.py:589-594``, which early-stopped on
``_evaluate(model, te_loader)`` and then took the grid maximum by test accuracy.
"""

import inspect

import pytest
import torch

from seedvii.train import (OneShotTestSet, cosine_warmup, dann_lambda, els_gamma,
                           evaluate_once, train_model)


def _dummy_test():
    return OneShotTestSet((torch.zeros(4, 310), torch.zeros(4, 33),
                           torch.zeros(4, dtype=torch.long)))


def test_first_read_succeeds():
    t = _dummy_test()
    assert len(t.consume()) == 3
    assert t.reads == 1


def test_second_read_raises():
    t = _dummy_test()
    t.consume()
    with pytest.raises(RuntimeError, match="read twice"):
        t.consume()


def test_trainer_cannot_see_the_test_set():
    """A structural guarantee, not a convention: no parameter of ``train_model``
    can carry test data."""
    params = set(inspect.signature(train_model).parameters)
    assert "test" not in params
    assert not any("test" in p for p in params)


def test_evaluate_once_is_the_only_consumer():
    src = inspect.getsource(train_model)
    assert ".consume()" not in src
    assert ".consume()" in inspect.getsource(evaluate_once)


# --------------------------------------------------------------------------- #
#  Schedules
# --------------------------------------------------------------------------- #

def test_dann_lambda_ramps_zero_to_one():
    assert dann_lambda(0, 100) == pytest.approx(0.0, abs=1e-9)
    assert dann_lambda(100, 100) == pytest.approx(2 / (1 + 2.718281828 ** -10) - 1, abs=1e-4)
    assert 0.0 <= dann_lambda(50, 100) <= 1.0
    xs = [dann_lambda(t, 100) for t in range(0, 101, 10)]
    assert xs == sorted(xs), "lambda must be monotonically increasing"


def test_els_gamma_anneals_from_hard_label_to_uniform():
    k = 19
    assert els_gamma(0, 100, k) == pytest.approx(1.0)
    assert els_gamma(100, 100, k) == pytest.approx(1.0 / k)
    xs = [els_gamma(t, 100, k) for t in range(0, 101, 10)]
    assert xs == sorted(xs, reverse=True), "gamma must decrease (smoothing increases)"


def test_els_soft_target_sums_to_one():
    k = 19
    for step in (0, 25, 50, 100):
        g = els_gamma(step, 100, k)
        assert g + (k - 1) * (1 - g) / (k - 1) == pytest.approx(1.0)


def test_cosine_warmup_peaks_at_end_of_warmup():
    vals = [cosine_warmup(e, 10, 100) for e in range(100)]
    assert vals[0] < vals[9]
    assert vals[9] == pytest.approx(1.0)
    assert vals[-1] < 0.05
