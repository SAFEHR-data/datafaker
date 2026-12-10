"""4b Re-identification risk: whether patients stand out on known attributes."""

from datafaker.assessment.checks.base import NotImplementedCheck
from datafaker.assessment.domains import Domain


class KAnonymity(NotImplementedCheck):
    """Smallest group of synthetic patients sharing the quasi-identifiers."""

    name = "k_anonymity"
    domain = Domain.PRIVACY
    group = "reidentification"


class LDiversity(NotImplementedCheck):
    """Fewest distinct sensitive values within any quasi-identifier group."""

    name = "l_diversity"
    domain = Domain.PRIVACY
    group = "reidentification"
