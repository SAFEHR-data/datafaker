"""Unit tests for the hex-string proposer."""

import re
import secrets
from collections.abc import Sequence

from sqlalchemy import (
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
)

from datafaker.proposers.hex import HexProposer, HexProposerFactory
from tests.utils import DatafakerTestCase

HEX_64 = re.compile(r"^[0-9a-f]{64}$")


def _hashes(count: int) -> list[str]:
    """Return ``count`` different 64-character lowercase hex strings."""
    return [secrets.token_hex(32) for _ in range(count)]


class HexProposerFactoryUnitTests(DatafakerTestCase):
    """When is a column recognised as hex"""

    def setUp(self) -> None:
        """Set up an in-memory engine the factory can actually query."""
        super().setUp()
        self.engine = create_engine("sqlite:///:memory:")
        self.metadata = MetaData()
        self.factory = HexProposerFactory()

    def _make_real_table(self, *columns: Column, name: str = "t") -> Table:
        """Build and physically create a table."""
        table = Table(name, self.metadata, *columns)
        self.metadata.create_all(self.engine)
        return table

    def _insert(self, table: Table, column: Column, values: Sequence[object]) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                table.insert(), [{column.name: value} for value in values]
            )

    def _assert_proposed(self, column: Column) -> None:
        proposers = self.factory.get_proposers([column], self.engine)
        self.assertEqual(len(proposers), 1)
        self.assertIsInstance(proposers[0], HexProposer)

    def _assert_not_proposed(self, column: Column) -> None:
        self.assertEqual(self.factory.get_proposers([column], self.engine), [])

    # -- Columns that should be recognised ----------------------------------

    def test_unique_column_with_hashes_is_proposed(self) -> None:
        """A unique VARCHAR(64) of lowercase 64-char hex."""
        table = self._make_real_table(Column("h", String(64), unique=True))
        self._insert(table, table.c.h, _hashes(20))
        self._assert_proposed(table.c.h)

    def test_primary_key_with_hashes_is_proposed(self) -> None:
        """A primary key is unique."""
        table = self._make_real_table(Column("h", String(64), primary_key=True))
        self._insert(table, table.c.h, _hashes(20))
        self._assert_proposed(table.c.h)

    def test_unique_index_with_hashes_is_proposed(self) -> None:
        """Uniqueness from a unique index."""
        table = Table("t", self.metadata, Column("h", String(64)))
        Index("ix_t_h", table.c.h, unique=True)
        self.metadata.create_all(self.engine)
        self._insert(table, table.c.h, _hashes(20))
        self._assert_proposed(table.c.h)

    def test_unconstrained_length_column_is_proposed(self) -> None:
        """A length-less String is judged by content."""
        table = self._make_real_table(Column("h", String(), unique=True))
        self._insert(table, table.c.h, _hashes(20))
        self._assert_proposed(table.c.h)

    def test_a_few_malformed_values_are_tolerated(self) -> None:
        """At least 90% of the sample matching."""
        table = self._make_real_table(Column("h", String(64), unique=True))
        self._insert(table, table.c.h, _hashes(18) + ["not-a-hash-1", "not-a-hash-2"])
        self._assert_proposed(table.c.h)

    def test_nulls_are_ignored_when_sampling(self) -> None:
        """Only non-null values are sampled."""
        table = self._make_real_table(Column("h", String(64), unique=True))
        self._insert(table, table.c.h, _hashes(20) + [None] * 30)
        self._assert_proposed(table.c.h)

    # -- Columns that should not be recognised -------------------------------

    def test_non_unique_column_is_not_proposed(self) -> None:
        """Without a uniqueness guarantee, the same hash may repeat (for example one
        patient with many rows), which random unique values would lose."""
        table = self._make_real_table(Column("h", String(64)))
        repeated = _hashes(5) * 4
        self._insert(table, table.c.h, repeated)
        self._assert_not_proposed(table.c.h)

    def test_part_of_composite_primary_key_is_not_proposed(self) -> None:
        """Only the combination of a composite primary key is unique, so the
        hash column alone may repeat (one file for many patients)."""
        table = self._make_real_table(
            Column("patient_id", Integer, primary_key=True),
            Column("h", String(64), primary_key=True),
        )
        repeated = _hashes(5) * 4
        with self.engine.begin() as connection:
            connection.execute(
                table.insert(),
                [{"patient_id": i, "h": h} for i, h in enumerate(repeated)],
            )
        self._assert_not_proposed(table.c.h)

    def test_foreign_key_column_is_not_proposed(self) -> None:
        """A foreign key gets its values from the generated parent rows."""
        parent = Table(
            "parent", self.metadata, Column("h", String(64), primary_key=True)
        )
        child = Table(
            "child",
            self.metadata,
            Column("h", String(64), ForeignKey("parent.h"), unique=True),
        )
        self.metadata.create_all(self.engine)
        values = _hashes(20)
        self._insert(parent, parent.c.h, values)
        self._insert(child, child.c.h, values)
        self._assert_not_proposed(child.c.h)

    def test_values_not_matching_the_pattern_are_not_proposed(self) -> None:
        """Only exactly 64 lowercase hex digits count."""
        cases = {
            "upper case": [h.upper() for h in _hashes(20)],
            "40 chars (SHA-1)": [secrets.token_hex(20) for _ in range(20)],
            "32 chars (MD5)": [secrets.token_hex(16) for _ in range(20)],
            "non-hex chars": [f"{i:02d}" + "g" * 62 for i in range(20)],
        }
        for index, (label, values) in enumerate(cases.items()):
            with self.subTest(label):
                table = self._make_real_table(
                    Column("h", String(64), unique=True), name=f"t{index}"
                )
                self._insert(table, table.c.h, values)
                self._assert_not_proposed(table.c.h)

    def test_mostly_malformed_values_are_not_proposed(self) -> None:
        """Below 90% matching, the column is not treated as hex."""
        table = self._make_real_table(Column("h", String(64), unique=True))
        self._insert(table, table.c.h, _hashes(10) + [f"code-{i}" for i in range(10)])
        self._assert_not_proposed(table.c.h)

    def test_declared_length_too_short_is_not_proposed(self) -> None:
        """A column declared shorter than 64 cannot hold the generated values."""
        table = self._make_real_table(Column("h", String(40), unique=True))
        self._insert(table, table.c.h, _hashes(20))
        self._assert_not_proposed(table.c.h)

    def test_empty_table_is_not_proposed(self) -> None:
        """Empty table."""
        table = self._make_real_table(Column("h", String(64), unique=True))
        self._assert_not_proposed(table.c.h)

    def test_non_string_column_is_not_proposed(self) -> None:
        """Only text columns are considered."""
        table = self._make_real_table(Column("h", Integer, unique=True))
        self._insert(table, table.c.h, list(range(20)))
        self._assert_not_proposed(table.c.h)

    def test_multi_column_is_not_proposed(self) -> None:
        """One hex value per row can't fill several merged columns."""
        table = self._make_real_table(
            Column("a", String(64), unique=True),
            Column("b", String(64), unique=True),
        )
        with self.engine.begin() as connection:
            connection.execute(
                table.insert(),
                [{"a": a, "b": b} for a, b in zip(_hashes(20), _hashes(20))],
            )
        proposers = self.factory.get_proposers([table.c.a, table.c.b], self.engine)
        self.assertEqual(proposers, [])


class HexProposerUnitTests(DatafakerTestCase):
    """Tests for what ``HexProposer`` generates and what it records."""

    def setUp(self) -> None:
        """Make a proposer to test."""
        super().setUp()
        self.proposer = HexProposer()

    def test_config_output(self) -> None:
        """Check what is written to config.yaml and how the proposer is ranked."""
        self.assertEqual(
            self.proposer.function_name(), "generic.cryptographic.token_hex"
        )
        self.assertEqual(self.proposer.nominal_kwargs(), {})
        self.assertEqual(self.proposer.actual_kwargs(), {})
        self.assertTrue(self.proposer.guarantees_fresh_uniqueness())

    def test_generated_values_are_64_lowercase_hex(self) -> None:
        """Every generated value has the same shape as the real ones."""
        values = self.proposer.generate_data(50)
        self.assertEqual(len(values), 50)
        for value in values:
            self.assertRegex(value, HEX_64)


class HexProposerScenarioTests(DatafakerTestCase):
    """A unique hash column with more than 500 rows."""

    def test_more_rows_than_choice_can_handle(self) -> None:
        """600 generated hashes all fit in a unique column."""
        engine = create_engine("sqlite:///:memory:")
        metadata = MetaData()
        source = Table("source", metadata, Column("h", String(64), unique=True))
        fake = Table("fake", metadata, Column("h", String(64), unique=True))
        metadata.create_all(engine)
        real_values = _hashes(600)
        with engine.begin() as connection:
            connection.execute(source.insert(), [{"h": h} for h in real_values])

        proposers = HexProposerFactory().get_proposers([source.c.h], engine)
        self.assertEqual(len(proposers), 1)
        generated = proposers[0].generate_data(600)

        # No real hash is copied into the fake data.
        self.assertFalse(set(generated) & set(real_values))
        # The unique constraint accepts all 600 (raises IntegrityError if not).
        with engine.begin() as connection:
            connection.execute(fake.insert(), [{"h": h} for h in generated])
