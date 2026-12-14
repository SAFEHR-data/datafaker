"""Tests for the pre-release assessment package and the assess CLI."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy
import pytest
import yaml
from typer import Exit

from datafaker.assessment.checks.base import CheckResult, Threshold
from datafaker.assessment.domains import DOMAIN_GROUPS, Domain, Outcome, gate_outcome
from datafaker.assessment.thresholds import load_thresholds


def test_judge() -> None:
    """Hard limits fail; review bands inside them need review."""
    threshold = Threshold(min=10, review_below=15)
    assert threshold.judge(4) == Outcome.FAIL
    assert threshold.judge(12) == Outcome.REVIEW
    assert threshold.judge(20) == Outcome.PASS
    upper = Threshold(max=0.55, review_above=0.52)
    assert upper.judge(0.6) == Outcome.FAIL
    assert upper.judge(0.53) == Outcome.REVIEW
    assert upper.judge(0.5) == Outcome.PASS


@pytest.mark.parametrize(
    "bad_value_should_always_fail",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        numpy.nan,
        numpy.inf,
        None,
    ],
)
def test_judge_error_modes(bad_value_should_always_fail: Any) -> None:
    """Check that bad values fail checks."""
    threshold = Threshold(min=0, max=1)
    assert threshold.judge(bad_value_should_always_fail) == Outcome.FAIL


def test_gate_takes_worst_outcome_that_ran() -> None:
    """Skipped checks do not affect a gate; no checks means not assessed."""
    assert (
        gate_outcome([Outcome.PASS, Outcome.REVIEW, Outcome.SKIPPED]) == Outcome.REVIEW
    )
    assert gate_outcome([Outcome.PASS, Outcome.FAIL]) == Outcome.FAIL
    assert gate_outcome([Outcome.SKIPPED]) == Outcome.NOT_ASSESSED


@pytest.mark.parametrize(
    "bad_details",
    [
        {"rows": [1, 2]},
        {"columns": {"a": [1, 2]}},
        {"numpy array": numpy.array([1, 2])},
        # For now, we fail on numpy scalars too fix this if we decide to allow them
        {"numpy 32 bit float": numpy.float32(1.0)},
        {"numpy 32 bit int": numpy.int32(1)},
        {"numpy 64 bit int": numpy.int64(1)},
    ],
)
def test_check_result_rejects_non_scalar_details(bad_details: Any) -> None:
    """A result cannot carry rows, infinite, or other non-scalar data."""
    with pytest.raises(TypeError):
        CheckResult(
            name="bad details result",
            domain=Domain.PRIVACY,
            outcome=Outcome.FAIL,
            details=bad_details,
        )


@pytest.mark.parametrize(
    "good_details",
    [
        {"int": 1},
        {"float": 1.0},
        {"str": "a"},
        {"bool": True},
        {"bool": False},
        {"none": None},
        {"numpy": numpy.float64(1.0)},
    ],
)
def test_check_result_accepts_valid_details(good_details: Any) -> None:
    """A result can carry scalar data."""
    _ = CheckResult(
        name="bad details result",
        domain=Domain.PRIVACY,
        outcome=Outcome.FAIL,
        details=good_details,
    )


@pytest.mark.parametrize(
    "domains,valid",
    [
        ({"structure": {"example": {"min": 1}}}, True),
        ({"privacy": {"disclosure": {"example": {"min": 1}}}}, True),
        ({"structur": {"example": {"min": 1}}}, False),
        ({"privacy": {"disclosur": {"example": {"min": 1}}}}, False),
        ({"structure": {"example": {"min": "invalid"}}}, False),
        ({"privacy": {"disclosure": {"example": {"min": "invalid"}}}}, False),
    ],
)
def test_domain_and_privacy_group_validation(
    tmp_path: Path, domains: dict[str, Any], valid: bool
) -> None:
    """Validate names in Python while preserving domain-specific shapes."""
    path = tmp_path / "thresholds.yaml"
    path.write_text(
        yaml.safe_dump({"profile": "test", "version": "1", "domains": domains}),
        encoding="utf-8",
    )
    if valid:
        assert len(load_thresholds(path).checks) == 1
    else:
        with pytest.raises(Exit):
            load_thresholds(path)


def test_load_example_thresholds() -> None:
    """The example thresholds can be loaded without a check registry."""
    path = Path(__file__).resolve().parent.parent / "thresholds.yaml"
    config = load_thresholds(path)
    assert config.profile == "example"
    assert any(check.name == "primary_key_uniqueness" for check in config.checks)


def test_missing_thresholds_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing file reports an error without suggesting an unavailable command."""
    path = tmp_path / "missing.yaml"
    with pytest.raises(Exit):
        load_thresholds(path)
    assert f"Threshold file '{path}' not found." in caplog.text
    assert "make-thresholds" not in caplog.text


def test_malformed_thresholds_yaml(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Malformed YAML reports the file and exits with an error."""
    path = tmp_path / "malformed.yaml"
    path.write_text("domains: [unclosed", encoding="utf-8")
    with pytest.raises(Exit) as exc_info:
        load_thresholds(path)
    assert exc_info.value.exit_code == 1
    assert f"Threshold file '{path}' is not valid YAML:" in caplog.text


def test_another_domain_can_have_groups(tmp_path: Path) -> None:
    """A grouped domain can be configured without changing the schema."""
    data: dict[str, Any] = {
        "profile": "test",
        "version": "1",
        "domains": {"clinical": {"temporal": {"example": {"min": 1}}}},
    }
    with patch.dict(DOMAIN_GROUPS, {Domain.CLINICAL: {"temporal": "Temporal"}}):
        path = tmp_path / "thresholds.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        check = load_thresholds(path).checks[0]
        assert (check.domain, check.group, check.name) == (
            Domain.CLINICAL,
            "temporal",
            "example",
        )
        invalid_data = {
            "profile": "test",
            "version": "1",
            "domains": {"clinical": {"temporal": {"example": {"min": "invalid"}}}},
        }
        path.write_text(yaml.safe_dump(invalid_data), encoding="utf-8")
        with pytest.raises(Exit):
            load_thresholds(path)
