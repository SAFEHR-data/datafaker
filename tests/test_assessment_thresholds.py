"""Tests for the pre-release assessment package and the assess CLI."""

from typing import Any

from datafaker.assessment.checks.base import CheckResult, Threshold
from datafaker.assessment.domains import Domain, Outcome, gate_outcome
from tests.utils import DatafakerTestCase


class ThresholdTests(DatafakerTestCase):
    """Threshold limits, gates and the threshold file."""

    def test_judge(self) -> None:
        """Hard limits fail; review bands inside them need review."""
        threshold = Threshold(min=10, review_below=15)
        self.assertEqual(threshold.judge(4), Outcome.FAIL)
        self.assertEqual(threshold.judge(12), Outcome.REVIEW)
        self.assertEqual(threshold.judge(20), Outcome.PASS)
        upper = Threshold(max=0.55, review_above=0.52)
        self.assertEqual(upper.judge(0.6), Outcome.FAIL)
        self.assertEqual(upper.judge(0.53), Outcome.REVIEW)
        self.assertEqual(upper.judge(0.5), Outcome.PASS)

    def test_gate_takes_worst_outcome_that_ran(self) -> None:
        """Skipped checks do not affect a gate; no checks means not assessed."""
        self.assertEqual(
            gate_outcome([Outcome.PASS, Outcome.REVIEW, Outcome.SKIPPED]),
            Outcome.REVIEW,
        )
        self.assertEqual(gate_outcome([Outcome.PASS, Outcome.FAIL]), Outcome.FAIL)
        self.assertEqual(gate_outcome([Outcome.SKIPPED]), Outcome.NOT_ASSESSED)

    def test_result_rejects_non_scalar_details(self) -> None:
        """A result cannot carry rows or other non-scalar data."""
        leaky: dict[str, Any] = {"rows": [1, 2]}
        with self.assertRaises(TypeError):
            CheckResult(
                name="leaky",
                domain=Domain.PRIVACY,
                outcome=Outcome.FAIL,
                details=leaky,
            )
