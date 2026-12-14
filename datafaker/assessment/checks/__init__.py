"""The registry of assessment checks, keyed by their threshold-file names."""

from typing import Optional

from datafaker.assessment.checks.base import Check
from datafaker.assessment.checks.fidelity import (
    CorrelationPreservation,
    DistributionSimilarity,
)
from datafaker.assessment.checks.privacy.disclosure import (
    ExactMatchRate,
    MembershipInferenceAuc,
)
from datafaker.assessment.checks.privacy.reidentification import KAnonymity, LDiversity
from datafaker.assessment.checks.privacy.synthetic import DcrShare, Nndr
from datafaker.assessment.checks.structure import (
    Completeness,
    PrimaryKeyUniqueness,
    ReferentialIntegrity,
)
from datafaker.assessment.domains import Domain

ALL_CHECKS: list[type[Check]] = [
    PrimaryKeyUniqueness,
    ReferentialIntegrity,
    Completeness,
    DistributionSimilarity,
    CorrelationPreservation,
    ExactMatchRate,
    MembershipInferenceAuc,
    KAnonymity,
    LDiversity,
    DcrShare,
    Nndr,
]

_REGISTRY: dict[tuple[Domain, Optional[str], str], type[Check]] = {
    (c.domain, c.group, c.name): c for c in ALL_CHECKS
}


def get_check_class(
    domain: Domain, group: Optional[str], name: str
) -> Optional[type[Check]]:
    """
    Find the check class for a threshold-file entry.

    :param domain: The entry's domain.
    :param group: The privacy group, or None outside the privacy domain.
    :param name: The check's name.
    :return: The check class, or None if there is no such check.
    """
    return _REGISTRY.get((domain, group, name))
