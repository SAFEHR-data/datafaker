"""Base classes for assessment checks and their results."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, Optional, Union

from datafaker.assessment.domains import Domain, Outcome

if TYPE_CHECKING:
    from datafaker.assessment.context import AssessmentContext

#: A scalar value allowed in a result's details.
#: Scalars may still contain sensitive data; callers must avoid including it.
DetailValue = Union[int, float, str, bool, None]


@dataclass(frozen=True)
class Threshold:
    """
    The acceptance limits for one check, from the threshold file.

    ``min``/``max`` are hard limits: outside them the check fails.
    ``review_below``/``review_above`` mark a band inside the limits where the
    check passes the hard limit but needs a person to look at it.
    """

    min: Optional[float] = None
    max: Optional[float] = None
    review_below: Optional[float] = None
    review_above: Optional[float] = None

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> "Threshold":
        """Build a threshold from a check's entry in the threshold file."""
        return cls(
            min=spec.get("min"),
            max=spec.get("max"),
            review_below=spec.get("review_below"),
            review_above=spec.get("review_above"),
        )

    def judge(self, value: float) -> Outcome:
        """
        Decide the outcome for a measured value.

        :param value: The value the check measured.
        :return: FAIL outside the hard limits, REVIEW inside a review band,
            otherwise PASS.
        """
        if value is None or not math.isfinite(value):
            # NaN or infinite values should always fail checks
            # None may be used for missing values which may not necessarily be
            # failures. But for now return FAIL for None values.
            return Outcome.FAIL
        if self.min is not None and value < self.min:
            return Outcome.FAIL
        if self.max is not None and value > self.max:
            return Outcome.FAIL
        if self.review_below is not None and value < self.review_below:
            return Outcome.REVIEW
        if self.review_above is not None and value > self.review_above:
            return Outcome.REVIEW
        return Outcome.PASS

    def describe(self) -> str:
        """Describe the limits briefly, for reports."""
        parts = []
        if self.min is not None:
            parts.append(f">= {self.min:g}")
        if self.max is not None:
            parts.append(f"<= {self.max:g}")
        return ", ".join(parts) if parts else "-"


@dataclass
class CheckResult:  # pylint: disable=too-many-instance-attributes
    """
    The outcome of one check.

    Intended for aggregate figures only. ``details`` values are restricted
    to scalars, but this alone does not prevent disclosure of sensitive data.
    """

    name: str
    domain: Domain
    outcome: Outcome
    value: Optional[float] = None
    threshold: Threshold = field(default_factory=Threshold)
    group: Optional[str] = None
    source: Optional[str] = None
    note: Optional[str] = None
    details: dict[str, DetailValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject any detail that is not a scalar."""
        for key, val in self.details.items():
            if not isinstance(val, (int, float, str, bool)) and val is not None:
                raise TypeError(
                    f"Detail '{key}' of check '{self.name}' must be a scalar,"
                    f" not {type(val).__name__}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Represent the result as JSON-compatible data."""
        result: dict[str, Any] = {
            "domain": self.domain.value,
            "name": self.name,
            "result": self.outcome.value,
            "value": self.value,
        }
        if self.group is not None:
            result["group"] = self.group
        for key in ("min", "max", "review_below", "review_above"):
            limit = getattr(self.threshold, key)
            if limit is not None:
                result[key] = limit
        if self.source is not None:
            result["source"] = self.source
        if self.note is not None:
            result["note"] = self.note
        if self.details:
            result["details"] = dict(self.details)
        return result


class Check(ABC):
    """
    One assessment check.

    A subclass measures a single value from the real and/or synthetic
    database. The runner compares it with the threshold from the threshold
    file. Subclasses set ``name`` (the key used in the threshold file) and
    ``domain``, and ``group`` for privacy checks.
    """

    name: ClassVar[str]
    domain: ClassVar[Domain]
    group: ClassVar[Optional[str]] = None

    @abstractmethod
    def measure(
        self, context: "AssessmentContext", spec: Mapping[str, Any]
    ) -> tuple[float, dict[str, DetailValue]]:
        """
        Measure the check's value.

        :param context: Connections, metadata and settings for this run.
        :param spec: This check's entry in the threshold file.
        :return: The measured value and any aggregate details for the report.
        :raise NotImplementedError: If the check is not implemented yet; the
            runner reports it as skipped.
        """

    def run(self, context: "AssessmentContext", spec: Mapping[str, Any]) -> CheckResult:
        """Measure the value and judge it against the threshold."""
        threshold = Threshold.from_spec(spec)
        value, details = self.measure(context, spec)
        return CheckResult(
            name=self.name,
            domain=self.domain,
            group=self.group,
            outcome=threshold.judge(value),
            value=value,
            threshold=threshold,
            source=spec.get("source"),
            details=details,
        )


class NotImplementedCheck(Check):
    """A check that is planned but not written yet; always skipped."""

    def measure(
        self, context: "AssessmentContext", spec: Mapping[str, Any]
    ) -> tuple[float, dict[str, DetailValue]]:
        """Raise, so the runner reports this check as skipped."""
        raise NotImplementedError(f"Check '{self.name}' is not implemented yet")
