"""The assessment report: gates, results and the files written for IG."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from prettytable import PrettyTable

from datafaker.assessment.checks.base import CheckResult
from datafaker.assessment.domains import PRIVACY_GROUPS, Domain, Outcome, gate_outcome

REPORT_JSON = "report.json"
REPORT_MARKDOWN = "report.md"
ISSUES_CSV = "issues.csv"

_SEVERITY_FOR = {
    Outcome.FAIL: "High",
    Outcome.ERROR: "High",
    Outcome.REVIEW: "Medium",
}


def _format_value(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}"


def _check_label(result: CheckResult) -> str:
    if result.group is not None:
        return f"{PRIVACY_GROUPS[result.group]}: {result.name}"
    return result.name


@dataclass
class AssessmentReport:
    """The results of one run, with its provenance."""

    provenance: dict[str, Any]
    results: list[CheckResult]

    @property
    def gates(self) -> dict[Domain, Outcome]:
        """Each domain's gate outcome: the worst outcome among its checks."""
        return {
            domain: gate_outcome(r.outcome for r in self.results if r.domain is domain)
            for domain in Domain
        }

    @property
    def overall(self) -> Outcome:
        """The worst gate outcome across all domains."""
        return gate_outcome(self.gates.values())

    def exit_code(self) -> int:
        """1 if any check failed or could not run, otherwise 0 (review included)."""
        return 1 if self.overall in (Outcome.FAIL, Outcome.ERROR) else 0

    def issues(self) -> list[dict[str, str]]:
        """Starting rows for the issues register: every fail, error and review."""
        rows: list[dict[str, str]] = []
        for result in self.results:
            if result.outcome not in _SEVERITY_FOR:
                continue
            rows.append(
                {
                    "id": f"I-{len(rows) + 1:03d}",
                    "domain": result.domain.label,
                    "check": _check_label(result),
                    "result": result.outcome.value,
                    "value": _format_value(result.value),
                    "threshold": result.threshold.describe(),
                    "severity": _SEVERITY_FOR[result.outcome],
                    "owner": "",
                    "action": "",
                    "retest": "",
                }
            )
        return rows

    def to_dict(self) -> dict[str, Any]:
        """Represent the report as JSON-compatible data."""
        return {
            "provenance": self.provenance,
            "overall": self.overall.value,
            "gates": {d.value: o.value for d, o in self.gates.items()},
            "checks": [r.to_dict() for r in self.results],
        }

    def summary_table(self) -> str:
        """A plain-text table of every check, for the terminal."""
        table = PrettyTable(["Domain", "Check", "Value", "Threshold", "Result"])
        table.align = "l"
        for result in self.results:
            outcome = result.outcome.value.upper()
            if result.note:
                outcome = f"{outcome} ({result.note})"
            table.add_row(
                [
                    result.domain.label,
                    _check_label(result),
                    _format_value(result.value),
                    result.threshold.describe(),
                    outcome,
                ]
            )
        gates = " | ".join(
            f"{d.label}: {o.value.upper()}" for d, o in self.gates.items()
        )
        return f"{table.get_string()}\nGates: {gates}\nOverall: {self.overall.value.upper()}"

    def to_markdown(self) -> str:
        """A readable report for the governance (Stage 2) handover."""
        thresholds = self.provenance["thresholds"]
        lines = [
            "# Synthetic data assessment report",
            "",
            f"**Overall: {self.overall.value.upper()}.** "
            "This technical assessment is not a release approval.",
            "",
        ]
        if not thresholds["approved"]:
            lines += [
                "> The threshold file has not been approved; results are provisional.",
                "",
            ]
        lines += [
            f"- Datafaker version: {self.provenance['datafaker_version']}",
            f"- Run at: {self.provenance['run_at']}",
            f"- Thresholds: {thresholds['profile']} {thresholds['version']}"
            f" (sha256 {thresholds['sha256'][:12]})",
            "",
            "## Gates",
            "",
            "| Domain | Result |",
            "| --- | --- |",
        ]
        lines += [f"| {d.label} | {o.value} |" for d, o in self.gates.items()]
        lines += [
            "",
            "## Checks",
            "",
            "| Domain | Check | Value | Threshold | Result | Source |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.results:
            result = r.outcome.value + (f" ({r.note})" if r.note else "")
            lines.append(
                f"| {r.domain.label} | {_check_label(r)} | {_format_value(r.value)}"
                f" | {r.threshold.describe()} | {result} | {r.source or ''} |"
            )
        dp = self.provenance["differential_privacy"]
        lines += [
            "",
            "## Differential privacy",
            "",
            f"{len(dp['queries'])} summary queries used differential privacy;"
            f" {dp['queries_without_dp']} did not.",
            "",
        ]
        return "\n".join(lines)

    def write(self, output_dir: Path) -> list[Path]:
        """
        Write ``report.json``, ``report.md`` and ``issues.csv``.

        :param output_dir: The directory to write into; created if needed.
        :return: The paths written.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / REPORT_JSON
        json_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        md_path = output_dir / REPORT_MARKDOWN
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        csv_path = output_dir / ISSUES_CSV
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            fields = [
                "id",
                "domain",
                "check",
                "result",
                "value",
                "threshold",
                "severity",
                "owner",
                "action",
                "retest",
            ]
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.issues())
        return [json_path, md_path, csv_path]
