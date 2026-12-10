"""Everything a check needs for one assessment run."""

from functools import cached_property
from typing import Any, Callable, Mapping

from sqlalchemy import Engine, MetaData

from datafaker.assessment.thresholds import ThresholdConfig
from datafaker.db_utils import create_db_engine, create_db_engine_dst, get_sync_engine
from datafaker.settings import (
    get_destination_dsn,
    get_destination_schema,
    get_source_dsn,
    get_source_schema,
)


def _source_engine() -> Engine:
    return get_sync_engine(create_db_engine(get_source_dsn(), get_source_schema()))


def _destination_engine() -> Engine:
    return get_sync_engine(
        create_db_engine_dst(get_destination_dsn(), get_destination_schema())
    )


class AssessmentContext:
    """
    Connections, metadata and settings shared by the checks of one run.

    Engines are created on first use, so a run whose checks only read the
    synthetic database never connects to the real one.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        thresholds: ThresholdConfig,
        metadata: MetaData,
        config: Mapping[str, Any],
        source_engine_factory: Callable[[], Engine] = _source_engine,
        destination_engine_factory: Callable[[], Engine] = _destination_engine,
    ) -> None:
        """
        Set up the context.

        :param thresholds: The parsed threshold file.
        :param metadata: The tables of the synthetic database (from ``orm.yaml``).
        :param config: The datafaker ``config.yaml``.
        :param source_engine_factory: Makes the engine for the real database.
        :param destination_engine_factory: Makes the engine for the synthetic database.
        """
        self.thresholds = thresholds
        self.metadata = metadata
        self.config = config
        self._source_engine_factory = source_engine_factory
        self._destination_engine_factory = destination_engine_factory

    @cached_property
    def source_engine(self) -> Engine:
        """The engine for the real (source) database."""
        return self._source_engine_factory()

    @cached_property
    def destination_engine(self) -> Engine:
        """The engine for the synthetic (destination) database."""
        return self._destination_engine_factory()
