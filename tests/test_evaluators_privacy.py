"""Unit tests for datafaker.evaluators.privacy."""

import pandas

from datafaker.evaluators.privacy import KAnonymity
from tests.utils import DatafakerTestCase


class PrivacyEvaluatorsUnitTests(DatafakerTestCase):
    """Privacy evaluators test case."""

    def setUp(self) -> None:
        super().setUp()
        self.measure = KAnonymity(quasi_identifiers=["age", "gender"])

    def tearDown(self) -> None:
        super().tearDown()

    def test_k_anonymity_unique(self) -> None:
        data = pandas.DataFrame(
            {
                "age": [25, 30, 25, 40, 30],
                "gender": ["M", "F", "M", "F", "M"],
            }
        )
        expected = 1  # The smallest group has size 1 (age=40, gender=F)
        obtained = self.measure.calculate(data)
        self.assertEqual(expected, obtained)

    def test_k_anonymity_multiple(self) -> None:
        data = pandas.DataFrame(
            {
                "age": [25, 30, 25, 30, 30],
                "gender": ["M", "M", "M", "M", "M"],
            }
        )
        expected = 2
        # The smallest group has size 2 (there are two 25 year old men)
        obtained = self.measure.calculate(data)
        self.assertEqual(expected, obtained)
