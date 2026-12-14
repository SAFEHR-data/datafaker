"""Tests for assessment threshold configuration."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from typer import Exit

from datafaker.assessment.domains import DOMAIN_GROUPS, Domain
from datafaker.assessment.thresholds import load_thresholds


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
    with patch("datafaker.assessment.thresholds.validate_check_names"):
        if valid:
            assert len(load_thresholds(path).checks) == 1
        else:
            with pytest.raises(Exit):
                load_thresholds(path)


def test_another_domain_can_have_groups(tmp_path: Path) -> None:
    """A grouped domain can be configured without changing the schema."""
    data: dict[str, Any] = {
        "profile": "test",
        "version": "1",
        "domains": {"clinical": {"temporal": {"example": {"min": 1}}}},
    }
    with (
        patch("datafaker.assessment.thresholds.validate_check_names"),
        patch.dict(DOMAIN_GROUPS, {Domain.CLINICAL: {"temporal": "Temporal"}}),
    ):
        path = tmp_path / "thresholds.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        check = load_thresholds(path).checks[0]
        assert (check.domain, check.group, check.name) == (
            Domain.CLINICAL,
            "temporal",
            "example",
        )
        data["domains"]["clinical"]["temporal"]["example"]["min"] = "invalid"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(Exit):
            load_thresholds(path)
