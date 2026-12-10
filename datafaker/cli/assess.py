"""
CLI subcommands for assessing a finished synthetic database before release.

All commands here belong to the "Assess Synthetic Data" rich help panel in the CLI.
"""

import shutil
from pathlib import Path

import typer

from datafaker.assessment.context import AssessmentContext
from datafaker.assessment.provenance import build_provenance
from datafaker.assessment.report import AssessmentReport
from datafaker.assessment.runner import run_assessment
from datafaker.assessment.thresholds import EXAMPLE_THRESHOLDS_PATH, load_thresholds
from datafaker.cli._defaults import (
    ASSESSMENT_DIRNAME,
    CONFIG_FILENAME,
    ORM_FILENAME,
    THRESHOLDS_FILENAME,
)
from datafaker.cli._load_metadata import load_metadata_for_output
from datafaker.utils import logger, read_config_file


def assess(
    thresholds_file: Path = typer.Option(
        THRESHOLDS_FILENAME,
        "--thresholds",
        help="The threshold file listing the checks and their limits",
        dir_okay=False,
    ),
    orm_file: Path = typer.Option(
        ORM_FILENAME,
        help="The name of the ORM yaml file",
        dir_okay=False,
    ),
    config_file: Path = typer.Option(
        CONFIG_FILENAME,
        help="The configuration file",
        dir_okay=False,
    ),
    output_dir: Path = typer.Option(
        ASSESSMENT_DIRNAME,
        help="Directory for report.json, report.md and issues.csv",
        file_okay=False,
    ),
) -> None:
    """Assess the synthetic database against a threshold file.

    Runs every check in the threshold file against the destination
    (synthetic) database, and the source database where a check needs it.
    Writes a report of aggregate results only, and exits with code 1 if
    any check fails or cannot run (review items do not change the exit code).

    Example:
        $ datafaker assess --thresholds thresholds.yaml
    """
    thresholds = load_thresholds(thresholds_file)
    config = read_config_file(config_file) if config_file.exists() else {}
    metadata = load_metadata_for_output(orm_file, config)
    context = AssessmentContext(thresholds, metadata, config)

    report = AssessmentReport(
        provenance=build_provenance(thresholds, config),
        results=run_assessment(context),
    )
    written = report.write(output_dir)

    logger.info("%s", report.summary_table())
    if not thresholds.approved:
        logger.warning("The threshold file is not approved; results are provisional.")
    logger.info("Written: %s", ", ".join(str(p) for p in written))
    raise typer.Exit(report.exit_code())


def make_thresholds(
    thresholds_file: Path = typer.Option(
        THRESHOLDS_FILENAME,
        "--thresholds",
        help="Where to write the example threshold file",
        dir_okay=False,
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite the threshold file if it exists.",
    ),
) -> None:
    """Write an example threshold file to start from.

    The example values are not approved limits. The body that approves
    releases should review every value before the file is used.

    Example:
        $ datafaker make-thresholds
    """
    if thresholds_file.exists() and not force:
        logger.error("%s already exists. Use --force to overwrite it.", thresholds_file)
        raise typer.Exit(1)
    shutil.copyfile(EXAMPLE_THRESHOLDS_PATH, thresholds_file)
    logger.info("Example thresholds written to %s", thresholds_file)
