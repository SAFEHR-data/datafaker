"""Propose configurable random identifiers for key columns."""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import Column, Engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.schema import UniqueConstraint
from sqlalchemy.types import Integer, SmallInteger, String

from datafaker.dialects import Random
from datafaker.proposers.base import Proposer, ProposerFactory, get_column_type
from datafaker.providers import DistributionProvider, compile_identifier_pattern
from datafaker.utils import logger

DEFAULT_ID_LENGTH = 8
SAMPLE_SIZE = 20
MIN_MATCHING_FRACTION = 0.9


def _sample_identifier_values(column: Column, engine: Engine) -> list[str] | None:
    """Sample existing values, or return ``None`` when none can be checked."""
    try:
        stmt = (
            select(column)
            .where(column.isnot(None))
            .order_by(Random())
            .limit(SAMPLE_SIZE)
        )
        with engine.connect() as connection:
            values = [str(row[0]) for row in connection.execute(stmt)]
    except SQLAlchemyError as exc:
        logger.warning(
            "Could not sample identifier values for %s.%s: %s",
            column.table.name,
            column.name,
            exc,
        )
        return None
    return values or None


def _infer_identifier_pattern(values: list[str]) -> str | None:
    """Infer an ``X``/``#`` template matching most sampled values."""
    if not values:
        return None
    template = []
    for char in values[0]:
        if char in "0123456789":
            template.append("#")
        elif char.isascii() and char.isalpha():
            template.append("X")
        else:
            template.append(char)
    pattern = "".join(template)
    if not any(char in {"X", "#"} for char in pattern):
        return None
    regex = compile_identifier_pattern(pattern)
    matching_fraction = sum(
        regex.fullmatch(value) is not None for value in values
    ) / len(values)
    return pattern if matching_fraction >= MIN_MATCHING_FRACTION else None


class FlexibleIdentifierProposer(Proposer):
    """Generate numeric IDs with an optional string pattern."""

    def __init__(
        self,
        length: int = DEFAULT_ID_LENGTH,
        output_type: str = "string",
        random_state: int | None = None,
        pattern: str | None = None,
    ) -> None:
        """Initialise a flexible identifier proposer."""
        self.length = length
        self.output_type = output_type
        self.random_state = random_state
        self.pattern = pattern
        self._generator = DistributionProvider()

    def function_name(self) -> str:
        """Get the name of the generator function to call."""
        return "dist_gen.flexible_identifier"

    def nominal_kwargs(self) -> dict[str, str]:
        """Get the arguments to be entered into ``config.yaml``."""
        return {
            "length": str(self.length),
            "output_type": repr(self.output_type),
            "random_state": repr(self.random_state),
            "pattern": repr(self.pattern),
        }

    def actual_kwargs(self) -> dict[str, Any]:
        """Get the arguments this generator was instantiated with."""
        return {
            "length": self.length,
            "output_type": self.output_type,
            "random_state": self.random_state,
            "pattern": self.pattern,
        }

    def generate_data(self, count: int) -> list[str | int]:
        """Generate ``count`` values for proposal previews."""
        if count < 0:
            raise ValueError("count must not be negative")
        return [
            self._generator.flexible_identifier(**self.actual_kwargs())
            for _ in range(count)
        ]


class FlexibleIdentifierProposerFactory(ProposerFactory):
    """Offer random ID generation for primary or single-column unique keys."""

    def get_proposers(
        self, columns: list[Column], engine: Engine
    ) -> Sequence[Proposer]:
        """Get the generators appropriate to these columns."""
        if len(columns) != 1:
            return []
        column = columns[0]
        if column.foreign_keys:
            return []

        single_column_unique = any(
            isinstance(constraint, UniqueConstraint)
            and len(constraint.columns) == 1
            and column.name in constraint.columns
            for constraint in column.table.constraints
        )
        if not (column.primary_key or column.unique or single_column_unique):
            return []

        column_type = get_column_type(column)
        if isinstance(column_type, String):
            sampled_values = _sample_identifier_values(column, engine)
            if sampled_values is not None:
                pattern = _infer_identifier_pattern(sampled_values)
                if pattern is None:
                    return []
                return [
                    FlexibleIdentifierProposer(
                        length=len(pattern),
                        pattern=pattern,
                    )
                ]
            length = min(DEFAULT_ID_LENGTH, column_type.length or DEFAULT_ID_LENGTH)
            if length < 1:
                return []
            return [FlexibleIdentifierProposer(length=length)]
        if isinstance(column_type, Integer) and not isinstance(
            column_type, SmallInteger
        ):
            return [FlexibleIdentifierProposer(output_type="int")]
        return []
