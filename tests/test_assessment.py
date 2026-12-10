"""Tests for the pre-release assessment package and the assess CLI."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import duckdb
import yaml
from sqlalchemy import Engine, create_engine
from typer import Exit
from typer.testing import CliRunner

from datafaker.assessment.checks.base import CheckResult, Threshold
from datafaker.assessment.checks.privacy.reidentification import KAnonymity
from datafaker.assessment.context import AssessmentContext
from datafaker.assessment.domains import Domain, Outcome, gate_outcome
from datafaker.assessment.provenance import (
    build_provenance,
    differential_privacy_summary,
)
from datafaker.assessment.report import AssessmentReport
from datafaker.assessment.runner import run_assessment
from datafaker.assessment.thresholds import (
    EXAMPLE_THRESHOLDS_PATH,
    ThresholdConfig,
    load_thresholds,
)
from datafaker.main import app
from datafaker.serialize_metadata import dict_to_metadata
from tests.utils import DatafakerTestCase

runner = CliRunner(mix_stderr=False)

ORM: dict[str, Any] = {
    "tables": {
        "person": {
            "columns": {
                "person_id": {"primary": True, "type": "INTEGER"},
                "year_of_birth": {"type": "INTEGER", "nullable": False},
            }
        },
        "visit": {
            "columns": {
                "visit_id": {"primary": True, "type": "INTEGER"},
                "person_id": {
                    "type": "INTEGER",
                    "foreign_keys": ["person.person_id"],
                },
            }
        },
    }
}

GOOD_DATA = [
    "CREATE TABLE person(person_id INT, year_of_birth INT)",
    "INSERT INTO person VALUES (1, 1980), (2, 1990)",
    "CREATE TABLE visit(visit_id INT, person_id INT)",
    "INSERT INTO visit VALUES (1, 1), (2, 2), (3, NULL)",
]

# One duplicate key, one orphaned foreign key, one null in a NOT NULL column.
BAD_DATA = [
    "CREATE TABLE person(person_id INT, year_of_birth INT)",
    "INSERT INTO person VALUES (1, 1980), (2, NULL), (2, 1990)",
    "CREATE TABLE visit(visit_id INT, person_id INT)",
    "INSERT INTO visit VALUES (1, 1), (2, 9), (3, NULL)",
]

STRUCTURE_ONLY = {
    "profile": "test",
    "version": "1",
    "domains": {
        "structure": {
            "primary_key_uniqueness": {"min": 1.0},
            "referential_integrity": {"min": 1.0},
            "completeness": {"min": 1.0, "source": "test source"},
        },
        "privacy": {"disclosure": {"exact_match_rate": {"max": 0.0}}},
    },
}


def _write_yaml(path: Path, data: Any) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _make_db(path: Path, statements: list[str]) -> str:
    con = duckdb.connect(str(path))
    for statement in statements:
        con.execute(statement)
    con.close()
    return f"duckdb:///{path}"


class ThresholdTests(DatafakerTestCase):
    """Threshold limits, gates and the threshold file."""

    def test_judge(self) -> None:
        """Hard limits fail; review bands inside them need review."""
        threshold = Threshold(min=10, review_below=15)
        self.assertEqual(threshold.judge(4), Outcome.FAIL)
        self.assertEqual(threshold.judge(12), Outcome.REVIEW)
        self.assertEqual(threshold.judge(20), Outcome.PASS)
        upper = Threshold(max=0.55, review_above=0.52)
        self.assertEqual(upper.judge(0.6), Outcome.FAIL)
        self.assertEqual(upper.judge(0.53), Outcome.REVIEW)
        self.assertEqual(upper.judge(0.5), Outcome.PASS)

    def test_gate_takes_worst_outcome_that_ran(self) -> None:
        """Skipped checks do not affect a gate; no checks means not assessed."""
        self.assertEqual(
            gate_outcome([Outcome.PASS, Outcome.REVIEW, Outcome.SKIPPED]),
            Outcome.REVIEW,
        )
        self.assertEqual(gate_outcome([Outcome.PASS, Outcome.FAIL]), Outcome.FAIL)
        self.assertEqual(gate_outcome([Outcome.SKIPPED]), Outcome.NOT_ASSESSED)

    def test_result_rejects_record_level_details(self) -> None:
        """A result cannot carry rows or other non-scalar data."""
        leaky: dict[str, Any] = {"rows": [1, 2]}
        with self.assertRaises(TypeError):
            CheckResult(
                name="leaky",
                domain=Domain.PRIVACY,
                outcome=Outcome.FAIL,
                details=leaky,
            )

    def test_example_thresholds_load(self) -> None:
        """The shipped example file is valid and names only known checks."""
        thresholds = load_thresholds(EXAMPLE_THRESHOLDS_PATH)
        self.assertFalse(thresholds.approved)
        names = {(c.domain, c.group, c.name) for c in thresholds.checks}
        self.assertIn((Domain.PRIVACY, "reidentification", "k_anonymity"), names)
        disabled = [c.name for c in thresholds.checks if not c.enabled]
        self.assertEqual(disabled, ["correlation_preservation"])

    def test_disabled_group_disables_its_checks(self) -> None:
        """'enabled: false' on a privacy group turns off every check in it."""
        with TemporaryDirectory() as tmp:
            data = {
                "profile": "p",
                "version": "1",
                "domains": {
                    "privacy": {
                        "disclosure": {
                            "enabled": False,
                            "exact_match_rate": {"max": 0.0},
                        },
                        "reidentification": {"k_anonymity": {"min": 10}},
                    }
                },
            }
            thresholds = load_thresholds(_write_yaml(Path(tmp) / "t.yaml", data))
        enabled = {c.name: c.enabled for c in thresholds.checks}
        self.assertEqual(enabled, {"exact_match_rate": False, "k_anonymity": True})

    def test_unknown_check_is_rejected(self) -> None:
        """A typo in a check name stops the run rather than being ignored."""
        with TemporaryDirectory() as tmp:
            data = {
                "profile": "p",
                "version": "1",
                "domains": {"structure": {"referential_integrty": {"min": 1}}},
            }
            with self.assertRaises(Exit):
                load_thresholds(_write_yaml(Path(tmp) / "t.yaml", data))

    def test_invalid_file_is_rejected(self) -> None:
        """A file that breaks the schema stops the run."""
        with TemporaryDirectory() as tmp:
            data = {"profile": "p", "domains": {}}  # no version
            with self.assertRaises(Exit):
                load_thresholds(_write_yaml(Path(tmp) / "t.yaml", data))


class AssessmentRunTests(DatafakerTestCase):
    """Running checks against a DuckDB synthetic database."""

    def setUp(self) -> None:
        """Make a temporary directory and threshold file."""
        super().setUp()
        self._tmp = TemporaryDirectory()  # pylint: disable=consider-using-with
        self.tmp = Path(self._tmp.name)
        self.thresholds = load_thresholds(
            _write_yaml(self.tmp / "thresholds.yaml", STRUCTURE_ONLY)
        )

    def tearDown(self) -> None:
        """Remove the temporary directory."""
        self._tmp.cleanup()
        super().tearDown()

    def _run(self, statements: list[str]) -> AssessmentReport:
        dsn = _make_db(self.tmp / "dst.duckdb", statements)

        def engine() -> Engine:
            return create_engine(dsn)

        context = AssessmentContext(
            self.thresholds,
            dict_to_metadata(ORM, None),
            {},
            source_engine_factory=engine,
            destination_engine_factory=engine,
        )
        return AssessmentReport(
            provenance=build_provenance(self.thresholds, {}),
            results=run_assessment(context),
        )

    def test_good_structure_passes(self) -> None:
        """A consistent database passes every structure check."""
        report = self._run(GOOD_DATA)
        outcomes = {r.name: r.outcome for r in report.results}
        self.assertEqual(outcomes["primary_key_uniqueness"], Outcome.PASS)
        self.assertEqual(outcomes["referential_integrity"], Outcome.PASS)
        self.assertEqual(outcomes["completeness"], Outcome.PASS)
        self.assertEqual(outcomes["exact_match_rate"], Outcome.SKIPPED)
        self.assertEqual(report.gates[Domain.STRUCTURE], Outcome.PASS)
        self.assertEqual(report.gates[Domain.PRIVACY], Outcome.NOT_ASSESSED)
        self.assertEqual(report.exit_code(), 0)

    def test_bad_structure_fails(self) -> None:
        """Duplicate keys, orphaned foreign keys and nulls are each caught."""
        report = self._run(BAD_DATA)
        results = {r.name: r for r in report.results}
        self.assertEqual(results["primary_key_uniqueness"].value, 0.5)
        self.assertEqual(
            results["referential_integrity"].details,
            {"foreign_key_values": 2, "orphaned_values": 1},
        )
        self.assertEqual(results["completeness"].details["null_values"], 1)
        self.assertEqual(report.gates[Domain.STRUCTURE], Outcome.FAIL)
        self.assertEqual(report.exit_code(), 1)
        self.assertEqual(len(report.issues()), 3)

    def test_check_that_cannot_run_is_an_error(self) -> None:
        """A database error becomes ERROR, with no error message in the report."""
        report = self._run([])  # no tables at all
        result = next(r for r in report.results if r.name == "completeness")
        self.assertEqual(result.outcome, Outcome.ERROR)
        assert result.note is not None
        self.assertNotIn("person", result.note)
        self.assertEqual(report.exit_code(), 1)

    def test_k_anonymity_joins_quasi_identifiers_across_tables(self) -> None:
        """Quasi-identifiers in FK-related tables are grouped per entity."""
        orm = {
            "tables": {
                "person": {
                    "columns": {
                        "person_id": {"primary": True, "type": "INTEGER"},
                        "year_of_birth": {"type": "INTEGER"},
                    }
                },
                "demographic": {
                    "columns": {
                        "person_id": {
                            "type": "INTEGER",
                            "foreign_keys": ["person.person_id"],
                        },
                        "gender": {"type": "VARCHAR(1)"},
                    }
                },
            }
        }
        metadata = dict_to_metadata(orm, None)
        thresholds = ThresholdConfig(
            profile="p",
            version="1",
            sha256="abc",
            approved=True,
            checks=[],
            entity={"table": "person", "id_column": "person_id"},
            quasi_identifiers=["year_of_birth", "gender"],
        )
        engine = create_engine("sqlite:///:memory:")
        metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(
                metadata.tables["person"].insert(),
                [
                    {"person_id": 1, "year_of_birth": 1980},
                    {"person_id": 2, "year_of_birth": 1980},
                ],
            )
            conn.execute(
                metadata.tables["demographic"].insert(),
                [
                    {"person_id": 1, "gender": "F"},
                    {"person_id": 2, "gender": "F"},
                ],
            )

        context = AssessmentContext(
            thresholds,
            metadata,
            {},
            destination_engine_factory=lambda: engine,
        )
        value, details = KAnonymity().measure(context, {})

        self.assertEqual(value, 2.0)
        self.assertEqual(details, {"entities_checked": 2})

    def test_report_files(self) -> None:
        """The report is written as JSON, Markdown and an issues CSV."""
        report = self._run(BAD_DATA)
        written = report.write(self.tmp / "out")
        self.assertEqual(
            [p.name for p in written], ["report.json", "report.md", "issues.csv"]
        )
        data = json.loads((self.tmp / "out" / "report.json").read_text())
        self.assertEqual(data["gates"]["structure"], "fail")
        self.assertEqual(data["provenance"]["thresholds"]["profile"], "test")
        completeness = next(c for c in data["checks"] if c["name"] == "completeness")
        self.assertEqual(completeness["source"], "test source")
        markdown = (self.tmp / "out" / "report.md").read_text()
        self.assertIn("not been approved", markdown)


class ProvenanceTests(DatafakerTestCase):
    """What the report records about the run."""

    def test_differential_privacy_summary(self) -> None:
        """Queries with a dp-query are listed with their budget."""
        config = {
            "src-stats": [
                {
                    "name": "a",
                    "query": "q",
                    "dp-query": "d",
                    "epsilon": 0.5,
                    "delta": 1e-5,
                },
                {"name": "b", "query": "q"},
            ]
        }
        self.assertEqual(
            differential_privacy_summary(config),
            {
                "queries": [{"query": "a", "epsilon": 0.5, "delta": 1e-5}],
                "queries_without_dp": 1,
            },
        )

    def test_provenance_records_threshold_hash(self) -> None:
        """The threshold file's hash goes into the report."""
        thresholds = ThresholdConfig(
            profile="p", version="1", sha256="abc", approved=True, checks=[]
        )
        provenance = build_provenance(thresholds, {})
        self.assertEqual(provenance["thresholds"]["sha256"], "abc")


class AssessCliTests(DatafakerTestCase):
    """The make-thresholds and assess commands."""

    def test_make_thresholds(self) -> None:
        """make-thresholds writes the example file and will not overwrite it."""
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "thresholds.yaml"
            result = runner.invoke(
                app, ["make-thresholds", "--thresholds", str(target)]
            )
            self.assertSuccess(result)
            self.assertEqual(target.read_text(), EXAMPLE_THRESHOLDS_PATH.read_text())
            again = runner.invoke(app, ["make-thresholds", "--thresholds", str(target)])
            self.assertFailure(again)

    def test_assess_end_to_end(self) -> None:
        """assess reads the destination database and writes the report."""
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dsn = _make_db(tmp_path / "dst.duckdb", GOOD_DATA)
            thresholds = _write_yaml(tmp_path / "thresholds.yaml", STRUCTURE_ONLY)
            orm = _write_yaml(tmp_path / "orm.yaml", ORM)
            out = tmp_path / "assessment"
            with patch.dict(os.environ, {"DST_DSN": dsn}):
                result = runner.invoke(
                    app,
                    [
                        "assess",
                        "--thresholds",
                        str(thresholds),
                        "--orm-file",
                        str(orm),
                        "--config-file",
                        str(tmp_path / "missing-config.yaml"),
                        "--output-dir",
                        str(out),
                    ],
                )
            self.assertSuccess(result)
            data = json.loads((out / "report.json").read_text())
            self.assertEqual(data["gates"]["structure"], "pass")
            self.assertTrue((out / "issues.csv").exists())
