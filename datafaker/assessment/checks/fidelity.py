"""Domain 3: statistical fidelity of the synthetic data to the real data.

Planned: these will reuse the metrics and distribution builders in
:mod:`datafaker.evaluators`, and take a ``subgroups`` option for subgroup
fidelity (which covers the fairness domain in core version 1).
"""

from datafaker.assessment.checks.base import NotImplementedCheck
from datafaker.assessment.domains import Domain


class DistributionSimilarity(NotImplementedCheck):
    """Mean per-column similarity: 1 - KS (numeric) or 1 - JSD (categorical)."""

    name = "distribution_similarity"
    domain = Domain.FIDELITY


class CorrelationPreservation(NotImplementedCheck):
    """1 - mean absolute difference between real and synthetic correlations."""

    name = "correlation_preservation"
    domain = Domain.FIDELITY
