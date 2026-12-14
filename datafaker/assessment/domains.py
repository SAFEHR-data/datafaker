"""The assessment domains, outcomes and gate logic."""

from collections.abc import Iterable
from enum import Enum


class Domain(str, Enum):
    """An assessment domain. Each domain is one release gate."""

    STRUCTURE = "structure"
    CLINICAL = "clinical"
    FIDELITY = "fidelity"
    PRIVACY = "privacy"
    UTILITY = "utility"
    FAIRNESS = "fairness"

    @property
    def label(self) -> str:
        """A human-readable name for the domain, with its number."""
        return _DOMAIN_LABELS[self]


_DOMAIN_LABELS = {
    Domain.STRUCTURE: "1 Structure and data quality",
    Domain.CLINICAL: "2 Clinical and temporal validity",
    Domain.FIDELITY: "3 Statistical fidelity",
    Domain.PRIVACY: "4 Privacy and disclosure risk",
    Domain.UTILITY: "5 Analytical utility",
    Domain.FAIRNESS: "6 Fairness and subgroups",
}

#: Subsections of the privacy domain, following OneLondon's draft framework.
PRIVACY_GROUPS: dict[str, str] = {
    "disclosure": "4a Disclosure risk",
    "reidentification": "4b Re-identification risk",
    "synthetic": "4c Synthetic-data privacy",
}


class Outcome(str, Enum):
    """The result of one check, or of a whole domain gate."""

    PASS = "pass"
    REVIEW = "review"
    FAIL = "fail"
    SKIPPED = "skipped"
    ERROR = "error"
    NOT_ASSESSED = "not assessed"


# Higher is worse. SKIPPED and NOT_ASSESSED do not affect a gate.
_SEVERITY = {
    Outcome.PASS: 1,
    Outcome.REVIEW: 2,
    Outcome.FAIL: 3,
    Outcome.ERROR: 4,
}


def gate_outcome(outcomes: Iterable[Outcome]) -> Outcome:
    """
    Combine check outcomes into one domain gate outcome.

    The gate takes the worst outcome among the checks that ran. A domain
    where no check ran is NOT_ASSESSED.

    :param outcomes: The outcomes of a domain's checks.
    :return: The gate's outcome.
    """
    ran = [o for o in outcomes if o in _SEVERITY]
    if not ran:
        return Outcome.NOT_ASSESSED
    return max(ran, key=lambda o: _SEVERITY[o])
