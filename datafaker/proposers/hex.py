"""Proposer for unique hex-string columns, such as 32-byte hashes.

Some datasets hold hashes (for example SHA-256 digests used as identifiers)
in a plain string column: 32 bytes written as 64 lowercase hex digits. When
such a column must be unique, resampling real values (``dist_gen.choice``)
cannot work once more rows are needed than the sample holds,
and it would copy real hashes into the synthetic data anyway. Instead this
proposes ``generic.cryptographic.token_hex``, whose default of 32 random
bytes gives exactly the same shape, from fresh random values.
"""

import re
import secrets
from collections.abc import Sequence
from typing import Any

from sqlalchemy import Column, Engine
from sqlalchemy.types import String

from datafaker.proposers.base import (
    Proposer,
    ProposerFactory,
    get_column_type,
    has_unique_constraint,
    sampled_match_fraction,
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

    Applies to a single ``String`` column that must be unique on its own (a
    single-column primary key or a unique constraint/index), is not a
    foreign key (its values come from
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
        # column.primary_key is also True for each column of a multi-column
        # primary key, where values can repeat (only the combination is unique).
        is_sole_primary_key = (
            column.primary_key and len(column.table.primary_key.columns) == 1
        )
        if not (is_sole_primary_key or has_unique_constraint([column])):
            return []
        if column_type.length is not None and column_type.length < HEX_LENGTH:
            return []
        matching_fraction = sampled_match_fraction(column, engine, HEX_PATTERN)
        if matching_fraction is None or matching_fraction < MIN_MATCHING_FRACTION:
            return []
        return [HexProposer()]
