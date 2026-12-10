"""Running the checks named in a threshold file."""

from datafaker.assessment.checks import get_check_class
from datafaker.assessment.checks.base import CheckResult, Threshold
from datafaker.assessment.context import AssessmentContext
from datafaker.assessment.domains import Outcome
from datafaker.assessment.thresholds import CheckSpec
from datafaker.utils import logger


def _skipped(spec: CheckSpec, note: str) -> CheckResult:
    return CheckResult(
        name=spec.name,
        domain=spec.domain,
        group=spec.group,
        outcome=Outcome.SKIPPED,
        threshold=Threshold.from_spec(spec.spec),
        source=spec.spec.get("source"),
        note=note,
    )


def run_check(spec: CheckSpec, context: AssessmentContext) -> CheckResult:
    """
    Run one check, turning a missing or failing implementation into a result.

    A check that raises is reported as ERROR with only the exception's type:
    database error messages can quote data values, so the full message goes
    to the log inside the secure environment, never into the report.

    :param spec: The check's entry in the threshold file.
    :param context: The run's connections and settings.
    :return: The check's result.
    """
    if not spec.enabled:
        return _skipped(spec, "disabled in the threshold file")
    check_class = get_check_class(spec.domain, spec.group, spec.name)
    if check_class is None:
        # load_thresholds rejects unknown names, so this is a programming error.
        raise ValueError(f"No check named {spec.name}")
    logger.debug("Running check %s", spec.name)
    try:
        return check_class().run(context, spec.spec)
    except NotImplementedError:
        return _skipped(spec, "not implemented yet")
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Check %s failed to run: %s", spec.name, exc)
        result = _skipped(spec, f"could not run ({type(exc).__name__}); see log")
        result.outcome = Outcome.ERROR
        return result


def run_assessment(context: AssessmentContext) -> list[CheckResult]:
    """
    Run every check in the context's threshold file, in file order.

    :param context: The run's connections, metadata and thresholds.
    :return: One result per check, including skipped ones.
    """
    return [run_check(spec, context) for spec in context.thresholds.checks]
