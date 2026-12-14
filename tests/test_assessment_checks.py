"""Tests for the pre-release assessment package and the assess CLI."""

from typing import Any

import numpy
import pytest

from datafaker.assessment.checks.base import CheckResult, Threshold
from datafaker.assessment.domains import Domain, Outcome, gate_outcome


def test_judge() -> None:
    """Hard limits fail; review bands inside them need review."""
    threshold = Threshold(min=10, review_below=15)
    assert threshold.judge(4) == Outcome.FAIL
    assert threshold.judge(12) == Outcome.REVIEW
    assert threshold.judge(20) == Outcome.PASS
    upper = Threshold(max=0.55, review_above=0.52)
    assert upper.judge(0.6) == Outcome.FAIL
    assert upper.judge(0.53) == Outcome.REVIEW
    assert upper.judge(0.5) == Outcome.PASS


@pytest.mark.parametrize(
    "bad_value_should_always_fail",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        numpy.nan,
        numpy.inf,
        None,
    ],
)
def test_judge_error_modes(bad_value_should_always_fail: Any) -> None:
    """Check that bad values fail checks."""
    threshold = Threshold(min=0, max=1)
    assert threshold.judge(bad_value_should_always_fail) == Outcome.FAIL


def test_gate_takes_worst_outcome_that_ran() -> None:
    """Skipped checks do not affect a gate; no checks means not assessed."""
    assert (
        gate_outcome([Outcome.PASS, Outcome.REVIEW, Outcome.SKIPPED]) == Outcome.REVIEW
    )
    assert gate_outcome([Outcome.PASS, Outcome.FAIL]) == Outcome.FAIL
    assert gate_outcome([Outcome.SKIPPED]) == Outcome.NOT_ASSESSED


@pytest.mark.parametrize(
    "bad_details",
    [
        {"rows": [1, 2]},
        {"columns": {"a": [1, 2]}},
        {"numpy array": numpy.array([1, 2])},
        # For now, we fail on numpy scalars too fix this if we decide to allow them
        {"numpy 32 bit float": numpy.float32(1.0)},
        {"numpy 32 bit int": numpy.int32(1)},
        {"numpy 64 bit int": numpy.int64(1)},
    ],
)
def test_check_result_rejects_non_scalar_details(bad_details: Any) -> None:
    """A result cannot carry rows, infinite, or other non-scalar data."""
    with pytest.raises(TypeError):
        CheckResult(
            name="bad details result",
            domain=Domain.PRIVACY,
            outcome=Outcome.FAIL,
            details=bad_details,
        )


@pytest.mark.parametrize(
    "good_details",
    [
        {"int": 1},
        {"float": 1.0},
        {"str": "a"},
        {"bool": True},
        {"bool": False},
        {"none": None},
        {"numpy": numpy.float64(1.0)},
    ],
)
def test_check_result_accepts_valid_details(good_details: Any) -> None:
    """A result can carry scalar data."""
    _ = CheckResult(
        name="bad details result",
        domain=Domain.PRIVACY,
        outcome=Outcome.FAIL,
        details=good_details,
    )
