"""Proposer for unique hex-string columns, such as 32-byte hashes.

Some datasets hold hashes (for example SHA-256 digests used as identifiers)
in a plain string column: 32 bytes written as 64 lowercase hex digits. When
such a column must be unique, resampling real values (``dist_gen.choice``)
cannot work once more rows are needed than the sample holds,
and it would copy real hashes into the synthetic data anyway. Instead this
proposes ``generic.cryptographic.token_hex``, whose default of 32 random
bytes gives exactly the same shape, from fresh random values.

A ``String`` column is only considered if it must be unique (a primary key
or a unique constraint/index) and is not a foreign key, and then only if
a sample of its real values is mostly hex of the right length.
"""

import re
import secrets
from collections.abc import Sequence
from typing import Any

from sqlalchemy import Column, Engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.types import String

from datafaker.dialects import random_sample
from datafaker.proposers.base import (
    Proposer,
    ProposerFactory,
    get_column_type,
    has_unique_constraint,
)

# Number of hex digits in each value: 32 bytes, two hex digits per byte.
# This matches the default output of ``generic.cryptographic.token_hex``.
HEX_LENGTH = 64

# Matches exactly HEX_LENGTH lowercase hex digits.
HEX_PATTERN = re.compile(rf"^[0-9a-f]{{{HEX_LENGTH}}}$")

# How many real (non-null) values to sample before deciding.
SAMPLE_SIZE = 20

# Fraction of the sample that must match HEX_PATTERN. Not 100%: a real
# column can have a handful of legacy/malformed values without that meaning
# the column as a whole isn't a hex column.
MIN_MATCHING_FRACTION = 0.9


def _sample_hex_looking_fraction(column: Column, engine: Engine) -> float | None:
    """Sample real values from ``column`` and return the fraction that look like hex.

    The sampled values are only matched against ``HEX_PATTERN``; they are
    not kept or logged, as on real data they are real identifiers.

    :return: The matching fraction in [0, 1], or None if no real (non-null)
        values could be sampled at all (e.g. an empty table).
    """
    try:
        stmt = random_sample(select(column).where(column.isnot(None)), SAMPLE_SIZE)
        with engine.connect() as connection:
            values = [row[0] for row in connection.execute(stmt)]
    except SQLAlchemyError:
        return None
    if not values:
        return None
    matches = sum(1 for value in values if HEX_PATTERN.match(str(value)))
    return matches / len(values)


class HexProposer(Proposer):
    """Generator of cryptographically random 64-digit hex strings.

    As with version 4 UUIDs, two independently generated values colliding is
    not structurally impossible, but with 256 bits of randomness it is
    treated, for ranking purposes, as a fresh-uniqueness guarantee.
    """

    def function_name(self) -> str:
        """Get the name of the generator function to call."""
        return "generic.cryptographic.token_hex"

    def guarantees_fresh_uniqueness(self) -> bool:
        """Treat 256-bit random values as fresh and unique for ranking purposes."""
        return True

    def nominal_kwargs(self) -> dict[str, str]:
        """Get the arguments to be entered into ``config.yaml``.

        None are needed: ``token_hex`` defaults to 32 bytes (64 hex digits).
        """
        return {}

    def actual_kwargs(self) -> dict[str, Any]:
        """Get the kwargs (summary statistics) this generator was instantiated with."""
        return {}

    def generate_data(self, count: int) -> list[Any]:
        """Generate ``count`` random hex strings."""
        return [secrets.token_hex(HEX_LENGTH // 2) for _ in range(count)]


class HexProposerFactory(ProposerFactory):
    """Propose a random hex generator for unique columns that hold hex strings.

    Applies to a single ``String`` column that must be unique (a primary key
    or a unique constraint/index), is not a foreign key (its values come from
    the generated parent rows instead), is declared long enough to hold
    ``HEX_LENGTH`` characters, and whose real sampled values are mostly
    ``HEX_LENGTH`` lowercase hex digits (see ``_sample_hex_looking_fraction``).
    """

    def get_proposers(
        self, columns: list[Column], engine: Engine
    ) -> Sequence[Proposer]:
        """Get the generators appropriate to these columns."""
        if len(columns) != 1:
            return []
        column = columns[0]
        column_type = get_column_type(column)
        if not isinstance(column_type, String) or column.foreign_keys:
            return []
        if not (column.primary_key or has_unique_constraint([column])):
            return []
        if column_type.length is not None and column_type.length < HEX_LENGTH:
            return []
        matching_fraction = _sample_hex_looking_fraction(column, engine)
        if matching_fraction is None or matching_fraction < MIN_MATCHING_FRACTION:
            return []
        return [HexProposer()]
