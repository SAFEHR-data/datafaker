"""The assessment domains, and aggregation logic."""

from collections.abc import Iterable
from enum import Enum


class Domain(str, Enum):
    """An assessment domain, which may contain multiple checks."""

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
    Domain.STRUCTURE: "Structure and data quality",
    Domain.CLINICAL: "Clinical and temporal validity",
    Domain.FIDELITY: "Statistical fidelity",
    Domain.PRIVACY: "Privacy and disclosure risk",
    Domain.UTILITY: "Analytical utility",
    Domain.FAIRNESS: "Fairness and subgroups",
}

#: Subsections of the privacy domain
PRIVACY_GROUPS: dict[str, str] = {
    "disclosure": "Disclosure risk",
    "reidentification": "Re-identification risk",
    "synthetic": "Synthetic-data privacy",
}

DOMAIN_GROUPS: dict[Domain, dict[str, str]] = {Domain.PRIVACY: PRIVACY_GROUPS}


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
