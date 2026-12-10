"""What a report records about how it was produced, for the audit trail."""

import importlib.metadata
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from datafaker.assessment.thresholds import ThresholdConfig


def differential_privacy_summary(config: Mapping[str, Any]) -> dict[str, Any]:
    """
    Summarise which ``src-stats`` queries use differential privacy.

    A query uses it when it has a ``dp-query`` (run through smartnoise-sql
    with the query's ``epsilon`` and ``delta``).

    :param config: The datafaker ``config.yaml``.
    :return: The DP queries with their budgets, and how many queries do not use DP.
    """
    queries = config.get("src-stats", []) or []
    dp_queries = [
        {
            "query": q.get("name"),
            "epsilon": q.get("epsilon"),
            "delta": q.get("delta"),
        }
        for q in queries
        if "dp-query" in q
    ]
    return {
        "queries": dp_queries,
        "queries_without_dp": len(queries) - len(dp_queries),
    }


def build_provenance(
    thresholds: ThresholdConfig,
    config: Mapping[str, Any],
    run_at: Optional[datetime] = None,
) -> dict[str, Any]:
    """
    Record the versions, files and settings behind an assessment.

    :param thresholds: The parsed threshold file.
    :param config: The datafaker ``config.yaml``.
    :param run_at: The time of the run; now if not given.
    :return: JSON-compatible provenance for the report.
    """
    when = run_at or datetime.now(timezone.utc)
    return {
        "datafaker_version": importlib.metadata.version("datafaker"),
        "run_at": when.isoformat(timespec="seconds"),
        "thresholds": {
            "profile": thresholds.profile,
            "version": thresholds.version,
            "approved": thresholds.approved,
            "sha256": thresholds.sha256,
        },
        "holdout_fraction": thresholds.holdout.get("fraction"),
        "differential_privacy": differential_privacy_summary(config),
    }
