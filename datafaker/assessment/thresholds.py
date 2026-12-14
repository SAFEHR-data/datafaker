"""Loading and validating the assessment threshold file."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping, Optional

import yaml
from jsonschema.exceptions import ValidationError
from jsonschema.validators import validate
from typer import Exit

from datafaker.assessment.domains import DOMAIN_GROUPS, Domain
from datafaker.utils import logger

THRESHOLDS_SCHEMA_PATH: Final[Path] = (
    Path(__file__).parent.parent / "json_schemas/thresholds_schema.json"
)
EXAMPLE_THRESHOLDS_PATH: Final[Path] = (
    Path(__file__).parent / "defaults/example_thresholds.yaml"
)


@dataclass(frozen=True)
class CheckSpec:
    """One check's entry in the threshold file."""

    domain: Domain
    name: str
    spec: Mapping[str, Any]
    group: Optional[str] = None
    enabled: bool = True


@dataclass(frozen=True)
class ThresholdConfig:  # pylint: disable=too-many-instance-attributes
    """A parsed threshold file."""

    profile: str
    version: str
    sha256: str
    approved: bool
    checks: list[CheckSpec]
    entity: Mapping[str, str] = field(default_factory=dict)
    holdout: Mapping[str, float] = field(default_factory=dict)
    quasi_identifiers: list[str] = field(default_factory=list)
    sensitive_columns: list[str] = field(default_factory=list)
    subgroups: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def _domain_checks(
    domain: Domain,
    checks: Mapping[str, Any],
    group: Optional[str],
    parent_enabled: bool,
) -> list[CheckSpec]:
    """Turn one domain's (or privacy group's) mapping into check specs."""
    enabled = parent_enabled and checks.get("enabled", True)
    return [
        CheckSpec(
            domain=domain,
            name=name,
            spec=spec,
            group=group,
            enabled=enabled and spec.get("enabled", True),
        )
        for name, spec in checks.items()
        if name != "enabled"
    ]


def parse_checks(domains: Mapping[str, Any]) -> list[CheckSpec]:
    """
    List every check in the ``domains`` section of a threshold file.

    :param domains: The ``domains`` mapping, already schema-validated.
    :return: The checks, in file order, with disabled ones marked.
    """
    specs: list[CheckSpec] = []
    for domain_name, checks in domains.items():
        try:
            domain = Domain(domain_name)
        except ValueError as exc:
            logger.error("Unknown assessment domain: %s", domain_name)
            raise Exit(1) from exc
        groups = DOMAIN_GROUPS.get(domain)
        if groups is not None:
            unknown_groups = [
                group for group in checks if group != "enabled" and group not in groups
            ]
            if unknown_groups:
                logger.error(
                    "Unknown %s groups: %s", domain.value, ", ".join(unknown_groups)
                )
                raise Exit(1)
            domain_enabled = checks.get("enabled", True)
            for group in groups:
                if group in checks:
                    specs.extend(
                        _domain_checks(domain, checks[group], group, domain_enabled)
                    )
        else:
            specs.extend(_domain_checks(domain, checks, None, True))
    return specs


def validate_check_names(specs: list[CheckSpec]) -> None:
    """
    Exit with an error if the file names a check datafaker does not have.

    :param specs: The checks from a threshold file.
    """
    # Imported here: the check registry imports every check module.
    # pylint: disable=import-outside-toplevel
    from datafaker.assessment.checks import get_check_class

    unknown = [
        f"{s.domain.value}{'.' + s.group if s.group else ''}.{s.name}"
        for s in specs
        if get_check_class(s.domain, s.group, s.name) is None
    ]
    if unknown:
        logger.error("Unknown checks in the threshold file: %s", ", ".join(unknown))
        raise Exit(1)


def load_thresholds(path: Path) -> ThresholdConfig:
    """
    Load, validate and parse a threshold file.

    :param path: The YAML threshold file.
    :return: The parsed thresholds, with the file's SHA-256 hash.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        logger.error(
            "Threshold file '%s' not found. Run make-thresholds to create one.", path
        )
        raise Exit(1) from exc
    data = yaml.safe_load(raw)
    schema = json.loads(THRESHOLDS_SCHEMA_PATH.read_text(encoding="utf-8"))
    domains_schema = schema["properties"]["domains"]
    domains_schema["properties"] = {
        domain.value: {"$ref": "#/$defs/grouped_domain"} for domain in DOMAIN_GROUPS
    }
    domains_schema["additionalProperties"] = {"$ref": "#/$defs/domain"}
    try:
        validate(data, schema)
    except ValidationError as exc:
        logger.error("The threshold file is invalid: %s", exc.message)
        raise Exit(1) from exc
    checks = parse_checks(data["domains"])
    validate_check_names(checks)
    return ThresholdConfig(
        profile=data["profile"],
        version=data["version"],
        sha256=hashlib.sha256(raw).hexdigest(),
        approved=data.get("approved", False),
        checks=checks,
        entity=data.get("entity", {}),
        holdout=data.get("holdout", {}),
        quasi_identifiers=data.get("quasi_identifiers", []),
        sensitive_columns=data.get("sensitive_columns", []),
        subgroups=data.get("subgroups", {}),
    )
