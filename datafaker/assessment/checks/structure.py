"""Domain 1: structure and data quality of the synthetic database.

These checks read only the synthetic database.
"""

# pylint cannot see that sqlalchemy's func.count is callable.
# pylint: disable=not-callable

from typing import TYPE_CHECKING, Any, Mapping

from sqlalchemy import Table, and_, func, select

from datafaker.assessment.checks.base import Check, DetailValue
from datafaker.assessment.domains import Domain

if TYPE_CHECKING:
    from datafaker.assessment.context import AssessmentContext


def _share(good: int, total: int) -> float:
    """Return ``good / total``, or 1.0 when there is nothing to count."""
    return 1.0 if total == 0 else good / total


class PrimaryKeyUniqueness(Check):
    """Share of tables whose primary key values are all distinct."""

    name = "primary_key_uniqueness"
    domain = Domain.STRUCTURE

    def measure(
        self, context: "AssessmentContext", spec: Mapping[str, Any]
    ) -> tuple[float, dict[str, DetailValue]]:
        """Count tables with duplicate primary keys."""
        tables = [t for t in context.metadata.sorted_tables if t.primary_key.columns]
        failing = 0
        with context.destination_engine.connect() as conn:
            for table in tables:
                pk_cols = list(table.primary_key.columns)
                distinct = select(*pk_cols).distinct().subquery()
                n_distinct = conn.execute(
                    select(func.count()).select_from(distinct)
                ).scalar_one()
                n_rows = conn.execute(
                    select(func.count()).select_from(table)
                ).scalar_one()
                if n_distinct != n_rows:
                    failing += 1
        return _share(len(tables) - failing, len(tables)), {
            "tables_checked": len(tables),
            "tables_with_duplicate_keys": failing,
        }


def _orphan_count(table: Table, conn: Any) -> tuple[int, int]:
    """Count foreign key values in ``table``, and those with no parent row."""
    total = 0
    orphans = 0
    for constraint in table.foreign_key_constraints:
        parent = constraint.referred_table
        child_cols = list(constraint.columns)
        parent_cols = [fk.column for fk in constraint.elements]
        not_null = and_(*(c.isnot(None) for c in child_cols))
        join_on = and_(*(c == p for c, p in zip(child_cols, parent_cols)))
        total += conn.execute(
            select(func.count()).select_from(table).where(not_null)
        ).scalar_one()
        orphans += conn.execute(
            select(func.count())
            .select_from(table.outerjoin(parent, join_on))
            .where(not_null, parent_cols[0].is_(None))
        ).scalar_one()
    return total, orphans


class ReferentialIntegrity(Check):
    """Share of non-null foreign key values that point to an existing row."""

    name = "referential_integrity"
    domain = Domain.STRUCTURE

    def measure(
        self, context: "AssessmentContext", spec: Mapping[str, Any]
    ) -> tuple[float, dict[str, DetailValue]]:
        """Count foreign key values without a matching parent row."""
        total = 0
        orphans = 0
        with context.destination_engine.connect() as conn:
            for table in context.metadata.sorted_tables:
                t_total, t_orphans = _orphan_count(table, conn)
                total += t_total
                orphans += t_orphans
        return _share(total - orphans, total), {
            "foreign_key_values": total,
            "orphaned_values": orphans,
        }


class Completeness(Check):
    """Share of values in non-nullable columns that are not null."""

    name = "completeness"
    domain = Domain.STRUCTURE

    def measure(
        self, context: "AssessmentContext", spec: Mapping[str, Any]
    ) -> tuple[float, dict[str, DetailValue]]:
        """Count nulls in columns declared NOT NULL."""
        total = 0
        nulls = 0
        with context.destination_engine.connect() as conn:
            for table in context.metadata.sorted_tables:
                # Only an explicit NOT NULL counts: orm.yaml columns without a
                # "nullable" key load as nullable=None, which is unknown.
                columns = [
                    c
                    for c in table.columns
                    if c.nullable is False and not c.primary_key
                ]
                if not columns:
                    continue
                n_rows = conn.execute(
                    select(func.count()).select_from(table)
                ).scalar_one()
                for column in columns:
                    total += n_rows
                    nulls += conn.execute(
                        select(func.count()).select_from(table).where(column.is_(None))
                    ).scalar_one()
        return _share(total - nulls, total), {
            "values_checked": total,
            "null_values": nulls,
        }
