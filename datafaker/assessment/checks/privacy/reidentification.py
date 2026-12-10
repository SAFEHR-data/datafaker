"""4b Re-identification risk: whether patients stand out on known attributes."""

from typing import TYPE_CHECKING, Any, Mapping

import pandas
from sqlalchemy import Table, and_, select

from datafaker.assessment.checks.base import Check, DetailValue, NotImplementedCheck
from datafaker.assessment.domains import Domain

if TYPE_CHECKING:
    from datafaker.assessment.context import AssessmentContext


def _k_anonymity(dataset: pandas.DataFrame, quasi_identifiers: list[str]) -> int:
    if dataset.empty:
        return 0
    group_sizes = dataset.groupby(quasi_identifiers, dropna=False).size()
    return int(group_sizes.min())


def _foreign_key_path(metadata: Any, start: Table, target: Table) -> list[Any]:
    """Find a shortest foreign-key path between two tables."""
    pending = [(start, [])]
    visited = {start}

    while pending:
        current, path = pending.pop(0)
        for child in metadata.sorted_tables:
            for constraint in child.foreign_key_constraints:
                parent = constraint.referred_table
                if current is child:
                    neighbor = parent
                elif current is parent:
                    neighbor = child
                else:
                    continue
                if neighbor in visited:
                    continue

                edge = (
                    child,
                    parent,
                    tuple((fk.parent, fk.column) for fk in constraint.elements),
                )
                next_path = path + [edge]
                if neighbor is target:
                    return next_path
                visited.add(neighbor)
                pending.append((neighbor, next_path))

    raise ValueError(
        f"No foreign-key path from table {start.name} to table {target.name}."
    )


def _quasi_identifier_query(
    context: "AssessmentContext", spec: Mapping[str, Any]
) -> tuple[Any, list[str], str]:
    """Build a query joining each quasi-identifier table to the entity table."""
    quasi_identifiers = list(
        spec.get("quasi_identifiers") or context.thresholds.quasi_identifiers
    )
    if not quasi_identifiers:
        raise ValueError("No quasi_identifiers set in the threshold file.")

    entity = context.thresholds.entity
    entity_table_name = entity.get("table")
    entity_id_name = entity.get("id_column")
    if not entity_table_name or not entity_id_name:
        raise ValueError(
            "Set entity.table and entity.id_column in the threshold file."
        )

    entity_table = context.metadata.tables.get(entity_table_name)
    if entity_table is None:
        raise ValueError(f"Entity table {entity_table_name} is not in orm.yaml.")
    if entity_id_name not in entity_table.c:
        raise ValueError(
            f"Entity table {entity_table_name} has no column {entity_id_name}."
        )

    columns = []
    for name in quasi_identifiers:
        matches = [
            table.c[name]
            for table in context.metadata.sorted_tables
            if name in table.c
        ]
        if not matches:
            raise ValueError(f"No table contains quasi-identifier column {name}.")
        if len(matches) > 1:
            tables = ", ".join(column.table.name for column in matches)
            raise ValueError(
                f"Quasi-identifier column {name} is ambiguous; found in {tables}."
            )
        columns.append(matches[0])

    from_clause = entity_table
    joined_tables = {entity_table}
    for column in columns:
        target = column.table
        if target in joined_tables:
            continue
        for child, parent, pairs in _foreign_key_path(
            context.metadata, entity_table, target
        ):
            if child in joined_tables and parent in joined_tables:
                continue
            new_table = parent if child in joined_tables else child
            on_clause = and_(
                *(
                    child_column == parent_column
                    for child_column, parent_column in pairs
                )
            )
            from_clause = from_clause.outerjoin(new_table, on_clause)
            joined_tables.add(new_table)

    entity_id_label = "__entity_id__"
    query = (
        select(
            entity_table.c[entity_id_name].label(entity_id_label),
            *(column.label(name) for name, column in zip(quasi_identifiers, columns)),
        )
        .select_from(from_clause)
        .distinct()
    )
    return query, quasi_identifiers, entity_id_label


class KAnonymity(Check):
    """
    K-anonymity measure of privacy.

    Smallest group of entities sharing the same quasi-identifier values.
    """

    name = "k_anonymity"
    domain = Domain.PRIVACY
    group = "reidentification"

    def measure(
        self, context: "AssessmentContext", spec: Mapping[str, Any]
    ) -> tuple[float, dict[str, DetailValue]]:
        """Compute k-anonymity for the configured entity table."""
        query, quasi_identifiers, entity_id_label = _quasi_identifier_query(
            context, spec
        )
        with context.destination_engine.connect() as conn:
            dataset = pandas.read_sql(query, conn)

        if dataset.groupby(entity_id_label).size().gt(1).any():
            raise ValueError(
                "Quasi-identifiers do not resolve to one row per configured entity."
            )
        dataset = dataset.drop(columns=[entity_id_label])
        value = _k_anonymity(dataset, quasi_identifiers)
        return float(value), {"entities_checked": len(dataset)}


class LDiversity(NotImplementedCheck):
    """Fewest distinct sensitive values within any quasi-identifier group."""

    name = "l_diversity"
    domain = Domain.PRIVACY
    group = "reidentification"
