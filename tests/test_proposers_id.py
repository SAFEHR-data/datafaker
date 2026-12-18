"""Tests for configurable identifier generation."""

import re

from sqlalchemy import (
    Column,
    ForeignKey,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Table,
    create_engine,
)
from sqlalchemy.schema import UniqueConstraint

from datafaker.make import FunctionCall
from datafaker.populate import call_function
from datafaker.proposers import everything_factory
from datafaker.proposers.ID import (
    FlexibleIdentifierProposer,
    FlexibleIdentifierProposerFactory,
)
from datafaker.providers import DistributionProvider
from tests.utils import DatafakerTestCase


class FlexibleIdentifierProviderTests(DatafakerTestCase):
    """Tests for the runtime generator used by generated Datafaker scripts."""

    def setUp(self) -> None:
        """Create a seeded provider for deterministic checks."""
        super().setUp()
        self.provider = DistributionProvider(seed=0)

    def test_string_identifier_has_requested_length_and_digits(self) -> None:
        values = [
            self.provider.flexible_identifier(length=8, random_state=42)
            for _ in range(100)
        ]
        self.assertTrue(
            all(
                isinstance(value, str) and re.fullmatch(r"\d{8}", value)
                for value in values
            )
        )

    def test_integer_identifier_has_requested_length_and_no_leading_zero(self) -> None:
        values = [
            self.provider.flexible_identifier(
                length=8, output_type="int", random_state=42
            )
            for _ in range(100)
        ]
        self.assertTrue(all(isinstance(value, int) for value in values))
        self.assertTrue(all(10_000_000 <= value <= 99_999_999 for value in values))

    def test_pattern_replaces_placeholders_and_preserves_literals(self) -> None:
        value = self.provider.flexible_identifier(
            pattern="AB-####-XX", random_state=42
        )
        self.assertRegex(value, r"^[A-Z]{2}-\d{4}-[A-Z]{2}$")

    def test_random_state_repeats_the_same_sequence(self) -> None:
        first_provider = DistributionProvider()
        second_provider = DistributionProvider()
        first = [
            first_provider.flexible_identifier(random_state=7) for _ in range(10)
        ]
        second = [
            second_provider.flexible_identifier(random_state=7) for _ in range(10)
        ]
        self.assertEqual(first, second)

    def test_invalid_options_raise_value_error(self) -> None:
        invalid_options = [
            {"output_type": "float"},
            {"length": 0},
            {"length": 19, "output_type": "int"},
            {"output_type": "int", "pattern": "###"},
            {"pattern": "literal"},
        ]
        for options in invalid_options:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.provider.flexible_identifier(**options)


class FlexibleIdentifierProposerFactoryTests(DatafakerTestCase):
    """Tests for automatic ID proposer discovery and runtime call wiring."""

    def setUp(self) -> None:
        """Set up a factory and a lightweight in-memory engine."""
        super().setUp()
        self.engine = create_engine("sqlite:///:memory:")
        self.factory = FlexibleIdentifierProposerFactory()

    def _create_table(self, *columns: Column) -> Table:
        """Create a table in SQLite for sample-based factory checks."""
        metadata = MetaData()
        table = Table("items", metadata, *columns)
        metadata.create_all(self.engine)
        return table

    def _insert_ids(self, table: Table, values: list[str]) -> None:
        """Insert identifier samples into a string column named ``id``."""
        with self.engine.begin() as connection:
            connection.execute(
                table.insert(), [{"id": value} for value in values]
            )

    def test_string_primary_key_gets_string_proposer(self) -> None:
        table = self._create_table(Column("id", String(12), primary_key=True))
        proposers = self.factory.get_proposers([table.c.id], self.engine)
        self.assertEqual(len(proposers), 1)
        self.assertIsInstance(proposers[0], FlexibleIdentifierProposer)
        self.assertEqual(proposers[0].actual_kwargs()["length"], 8)

    def test_short_string_key_uses_column_limit(self) -> None:
        table = self._create_table(Column("id", String(6), primary_key=True))
        proposer = self.factory.get_proposers([table.c.id], self.engine)[0]
        self.assertEqual(proposer.actual_kwargs()["length"], 6)

    def test_string_key_infers_template_from_existing_values(self) -> None:
        table = self._create_table(Column("id", String(8), primary_key=True))
        self._insert_ids(table, [f"ABC-{index:04d}" for index in range(20)])
        proposer = self.factory.get_proposers([table.c.id], self.engine)[0]
        self.assertEqual(proposer.actual_kwargs()["pattern"], "XXX-####")

    def test_string_key_with_nonmatching_values_is_not_proposed(self) -> None:
        table = self._create_table(Column("id", String(24), primary_key=True))
        self._insert_ids(
            table,
            [
                "Ada Lovelace",
                "Grace Hopper",
                "Alan Turing",
                "Katherine Johnson",
                "Edsger Dijkstra",
            ],
        )
        self.assertEqual(self.factory.get_proposers([table.c.id], self.engine), [])

    def test_integer_primary_key_gets_integer_proposer(self) -> None:
        metadata = MetaData()
        table = Table("items", metadata, Column("id", Integer, primary_key=True))
        proposer = self.factory.get_proposers([table.c.id], self.engine)[0]
        self.assertEqual(proposer.actual_kwargs()["output_type"], "int")

    def test_unique_column_gets_proposer_but_foreign_key_does_not(self) -> None:
        metadata = MetaData()
        table = Table(
            "items",
            metadata,
            Column("code", String(12)),
            UniqueConstraint("code"),
        )
        metadata.create_all(self.engine)
        self.assertEqual(
            len(self.factory.get_proposers([table.c.code], self.engine)), 1
        )

        Table("parent", metadata, Column("id", Integer, primary_key=True))
        child = Table(
            "child",
            metadata,
            Column("parent_id", Integer, ForeignKey("parent.id"), unique=True),
        )
        self.assertEqual(
            self.factory.get_proposers([child.c.parent_id], self.engine), []
        )

    def test_small_integer_primary_key_is_not_proposed(self) -> None:
        metadata = MetaData()
        table = Table(
            "items", metadata, Column("id", SmallInteger, primary_key=True)
        )
        self.assertEqual(self.factory.get_proposers([table.c.id], self.engine), [])

    def test_factory_is_registered_and_generator_call_resolves(self) -> None:
        metadata = MetaData()
        table = Table("items", metadata, Column("id", String(12), primary_key=True))
        metadata.create_all(self.engine)
        proposer = next(
            proposer
            for proposer in everything_factory({}, metadata).get_proposers(
                [table.c.id], self.engine
            )
            if isinstance(proposer, FlexibleIdentifierProposer)
        )
        symbols = {"dist_gen": DistributionProvider(seed=0)}
        value = call_function(
            FunctionCall(
                function_name=proposer.function_name(),
                args=[],
                kwargs=proposer.nominal_kwargs(),
            ),
            symbols,
        )
        self.assertTrue(re.fullmatch(r"\d{8}", value))
