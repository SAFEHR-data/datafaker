"""4c Synthetic-data privacy: distances between synthetic and real records."""

from datafaker.assessment.checks.base import NotImplementedCheck
from datafaker.assessment.domains import Domain


class DcrShare(NotImplementedCheck):
    """Share of synthetic records closer to training than to holdout records."""

    name = "dcr_share"
    domain = Domain.PRIVACY
    group = "synthetic"


class Nndr(NotImplementedCheck):
    """Nearest-neighbour distance ratio of synthetic to real records."""

    name = "nndr"
    domain = Domain.PRIVACY
    group = "synthetic"
