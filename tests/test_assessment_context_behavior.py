"""Test the behavior of the AssessmentContext class."""

from unittest.mock import MagicMock, patch

from sqlalchemy import MetaData

from datafaker.assessment.context import AssessmentContext
from tests.utils import get_test_settings


@patch("datafaker.assessment.context.get_sync_engine")
@patch("datafaker.assessment.context.create_db_engine")
@patch("datafaker.assessment.context.create_db_engine_dst")
def test_engines_not_created_if_never_called(
    create_destination: MagicMock, create_source: MagicMock, get_sync: MagicMock
) -> None:
    """Engines should not be created by the context constructor"""
    _ = AssessmentContext(metadata=MetaData(), config={})
    create_destination.assert_not_called()
    create_source.assert_not_called()
    get_sync.assert_not_called()


@patch("datafaker.assessment.context.get_sync_engine")
@patch("datafaker.assessment.context.create_db_engine")
@patch("datafaker.assessment.context.create_db_engine_dst")
def test_engines_created_on_first_use(
    create_destination: MagicMock, create_source: MagicMock, get_sync: MagicMock
) -> None:
    """Engines are created on first use"""
    context = AssessmentContext(metadata=MetaData(), config={})

    with patch("datafaker.settings.get_settings", return_velue=get_test_settings()):
        _ = context.destination_engine
        create_destination.assert_called_once()
        create_source.assert_not_called()
        get_sync.assert_called_once()

        _ = context.source_engine
        create_source.assert_called_once()
        assert get_sync.call_count == 2
