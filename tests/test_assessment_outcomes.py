"""Test the behavior of the Outcome class and related logic."""

import pytest

from datafaker.assessment.domains import _SEVERITY, Outcome, gate_outcome


def test_outcomes_sanity() -> None:
    """Outcomes are comparable"""
    clause = Outcome.PASS == Outcome.PASS
    assert clause is True
    assert Outcome.PASS == Outcome.PASS

    clause = Outcome.REVIEW == Outcome.REVIEW
    assert clause is True
    assert Outcome.REVIEW == Outcome.REVIEW

    clause = Outcome.FAIL == Outcome.FAIL
    assert clause is True
    assert Outcome.FAIL == Outcome.FAIL

    assert Outcome.PASS != Outcome.REVIEW != Outcome.FAIL


def test_outcome_importance_ordering() -> None:
    """Outcomes should be ordered."""

    assert _SEVERITY[Outcome.PASS] < _SEVERITY[Outcome.REVIEW]
    assert _SEVERITY[Outcome.REVIEW] < _SEVERITY[Outcome.FAIL]
    assert _SEVERITY[Outcome.FAIL] < _SEVERITY[Outcome.ERROR]


@pytest.mark.parametrize(
    "outcomes,expected_worst",
    [
        ([Outcome.PASS, Outcome.REVIEW, Outcome.SKIPPED], Outcome.REVIEW),
        ([Outcome.PASS, Outcome.FAIL, Outcome.PASS], Outcome.FAIL),
        ([Outcome.SKIPPED], Outcome.NOT_ASSESSED),
    ],
)
def test_gate_outcome_combination_takes_worst(
    outcomes: list[Outcome], expected_worst: Outcome
) -> None:
    """The gate outcome should be the worst of the outcomes that ran."""
    obtained = gate_outcome(outcomes)
    assert obtained == expected_worst
