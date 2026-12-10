"""4a Disclosure risk: whether real records leak into the synthetic data."""

from datafaker.assessment.checks.base import NotImplementedCheck
from datafaker.assessment.domains import Domain


class ExactMatchRate(NotImplementedCheck):
    """Share of synthetic rows (keys excluded) identical to a real row."""

    name = "exact_match_rate"
    domain = Domain.PRIVACY
    group = "disclosure"


class MembershipInferenceAuc(NotImplementedCheck):
    """How well an attacker tells training patients from holdout patients."""

    name = "membership_inference_auc"
    domain = Domain.PRIVACY
    group = "disclosure"
