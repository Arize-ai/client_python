"""Unit tests for src/arize/spans/client.py."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, Mock, create_autospec, patch

import pytest

from arize._flight.types import FlightRequestType
from arize._generated.api_client import SpansApi
from arize._generated.protocol.flight import flight_pb2
from arize.config import SDKConfiguration
from arize.spans.client import SpansClient, _log_flight_update_summary

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

# Base64 ID that passes is_resource_id() — decodes to "Project:123"
_PROJECT_ID = "UHJvamVjdDoxMjM="

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_sdk_config() -> Mock:
    """Provide a mock SDKConfiguration."""
    from arize.config import SDKConfiguration

    config = Mock(spec=SDKConfiguration)
    config.api_key = "test_api_key"
    return config


@pytest.fixture
def mock_api() -> Mock:
    """Provide a mock SpansApi instance."""
    return create_autospec(SpansApi, instance=True)


@pytest.fixture
def spans_client(mock_sdk_config: Mock, mock_api: Mock) -> SpansClient:
    """Provide a SpansClient with mocked internals."""
    with patch("arize._generated.api_client.SpansApi", return_value=mock_api):
        return SpansClient(
            sdk_config=mock_sdk_config,
            generated_client=Mock(),
        )


@pytest.fixture
def mock_flight_exporter() -> Mock:
    """Patch the spans-client flight stack; yields the mocked ArizeExportClient."""
    import pandas as pd

    mock_flight = MagicMock()
    mock_flight.__enter__ = Mock(return_value=mock_flight)
    mock_flight.__exit__ = Mock(return_value=False)

    mock_exporter = Mock()
    mock_exporter.export_to_df.return_value = pd.DataFrame()

    with (
        patch("arize.spans.client.ArizeFlightClient", return_value=mock_flight),
        patch(
            "arize.spans.client.ArizeExportClient", return_value=mock_exporter
        ),
    ):
        yield mock_exporter


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("request_type", "response"),
    [
        (
            FlightRequestType.ANNOTATION,
            flight_pb2.WriteSpanAnnotationResponse(records_updated=1),
        ),
        (
            FlightRequestType.EVALUATION,
            flight_pb2.WriteSpanEvaluationResponse(records_updated=1),
        ),
    ],
)
def test_flight_record_update_response_logs_complete_summary(
    request_type: FlightRequestType,
    response: flight_pb2.WriteSpanAnnotationResponse
    | flight_pb2.WriteSpanEvaluationResponse,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Record-update responses must not emit a missing-counts warning."""
    caplog.set_level(logging.INFO, logger="arize.spans.client")
    _log_flight_update_summary(
        project_name="test-project",
        total_spans=1,
        request_type=request_type,
        response=response,
    )

    assert len(caplog.records) == 1
    summary = caplog.records[0]
    assert summary.levelno == logging.INFO
    assert summary.message == "All spans processed"
    assert summary.spans_processed == 1
    assert summary.spans_updated == 1
    assert summary.spans_failed == 0
    assert summary.success_rate == 100.0
    assert summary.error_count == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("request_type", "response"),
    [
        (
            FlightRequestType.ANNOTATION,
            flight_pb2.WriteSpanAnnotationResponse(
                records_updated=1, unmatched_ids=["span-1", "span-2"]
            ),
        ),
        (
            FlightRequestType.EVALUATION,
            flight_pb2.WriteSpanEvaluationResponse(
                records_updated=1, unmatched_ids=["span-1", "span-2"]
            ),
        ),
    ],
)
def test_flight_record_update_response_logs_unmatched_ids_as_errors(
    request_type: FlightRequestType,
    response: flight_pb2.WriteSpanAnnotationResponse
    | flight_pb2.WriteSpanEvaluationResponse,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unmatched row ids must surface as per-row errors, not a silent 0-error partial success."""
    caplog.set_level(logging.INFO, logger="arize.spans.client")
    _log_flight_update_summary(
        project_name="test-project",
        total_spans=3,
        request_type=request_type,
        response=response,
    )

    assert len(caplog.records) == 3
    summary = caplog.records[0]
    assert summary.levelno == logging.INFO
    assert summary.spans_processed == 3
    assert summary.spans_updated == 1
    assert summary.spans_failed == 2
    assert summary.success_rate == pytest.approx(33.33)
    assert summary.error_count == 2

    error_records = caplog.records[1:]
    assert all(r.levelno == logging.ERROR for r in error_records)
    assert {r.span_id for r in error_records} == {"span-1", "span-2"}


@pytest.mark.unit
class TestSpansClientInit:
    """Tests for SpansClient.__init__()."""

    def test_stores_sdk_config(
        self, mock_sdk_config: Mock, mock_api: Mock
    ) -> None:
        """Constructor should store sdk_config on the instance."""
        with patch(
            "arize._generated.api_client.SpansApi", return_value=mock_api
        ):
            client = SpansClient(
                sdk_config=mock_sdk_config,
                generated_client=Mock(),
            )
        assert client._sdk_config is mock_sdk_config

    def test_creates_spans_api_with_generated_client(
        self, mock_sdk_config: Mock
    ) -> None:
        """Constructor should pass generated_client to SpansApi."""
        mock_generated_client = Mock()
        with patch(
            "arize._generated.api_client.SpansApi"
        ) as mock_spans_api_cls:
            SpansClient(
                sdk_config=mock_sdk_config,
                generated_client=mock_generated_client,
            )
        mock_spans_api_cls.assert_called_once_with(mock_generated_client)


@pytest.mark.unit
class TestSpansClientDelete:
    """Tests for SpansClient.delete_by_ids() and delete_by_time_range()."""

    @pytest.fixture(autouse=True)
    def _clear_warned(self) -> None:
        from arize import pre_releases

        pre_releases._WARNED.clear()

    def test_delete_raises_on_empty_span_ids(
        self, spans_client: SpansClient
    ) -> None:
        """delete_by_ids() should raise ValueError when span_ids is empty."""
        with pytest.raises(ValueError, match="span_ids must not be empty"):
            spans_client.delete_by_ids(project=_PROJECT_ID, span_ids=[])

    def test_delete_builds_request_and_calls_api(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_ids() should build a SPAN_IDS DeleteSpansRequest and call spans_delete."""
        with (
            patch(
                "arize._generated.api_client.DeleteSpansRequest"
            ) as mock_request_cls,
            patch(
                "arize._generated.api_client.DeleteSpansByIdsRequest"
            ) as mock_ids_cls,
        ):
            mock_body = Mock()
            mock_request_cls.return_value = mock_body

            spans_client.delete_by_ids(
                project=_PROJECT_ID,
                span_ids=["span-1", "span-2"],
            )

        mock_request_cls.assert_called_once_with(mock_ids_cls.return_value)
        mock_ids_cls.assert_called_once_with(
            delete_by="SPAN_IDS",
            project_id=_PROJECT_ID,
            span_ids=["span-1", "span-2"],
        )
        mock_api.delete_spans.assert_called_once_with(
            delete_spans_request=mock_body,
        )

    def test_delete_returns_api_response(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_ids() should propagate the return value from spans_delete."""
        expected = Mock()
        mock_api.delete_spans.return_value = expected

        with patch("arize._generated.api_client.DeleteSpansRequest"):
            result = spans_client.delete_by_ids(
                project=_PROJECT_ID,
                span_ids=["span-1"],
            )

        assert result is expected

    def test_delete_returns_response_on_full_success(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_ids() should return a DeleteSpansResponse with completed/deleted/not_deleted lists."""
        from arize._generated.api_client.models.delete_spans_response import (
            DeleteSpansResponse,
        )

        expected = DeleteSpansResponse(
            completed=True,
            deleted_span_ids=["span-1"],
            not_deleted_span_ids=[],
        )
        mock_api.delete_spans.return_value = expected

        with patch("arize._generated.api_client.DeleteSpansRequest"):
            result = spans_client.delete_by_ids(
                project=_PROJECT_ID,
                span_ids=["span-1"],
            )

        assert result is expected

    def test_delete_returns_queued_ids(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_ids() should expose queued span IDs."""
        from arize._generated.api_client.models.delete_spans_response import (
            DeleteSpansResponse,
        )

        mock_api.delete_spans.return_value = DeleteSpansResponse.from_dict(
            {
                "completed": True,
                "deleted_span_ids": ["span-1"],
                "queued_for_deletion_span_ids": ["span-2"],
                "not_deleted_span_ids": ["span-3"],
            }
        )

        with patch("arize._generated.api_client.DeleteSpansRequest"):
            result = spans_client.delete_by_ids(
                project=_PROJECT_ID,
                span_ids=["span-1", "span-2", "span-3"],
            )

        assert result.deleted_span_ids == ["span-1"]
        assert result.queued_for_deletion_span_ids == ["span-2"]
        assert result.not_deleted_span_ids == ["span-3"]

    def test_delete_whole_days_omits_span_ids(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_time_range() should send a TIME_RANGE request."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        end = datetime(2026, 1, 3, tzinfo=timezone.utc)
        with (
            patch(
                "arize._generated.api_client.DeleteSpansRequest"
            ) as mock_request_cls,
            patch(
                "arize._generated.api_client.DeleteSpansByTimeRangeRequest"
            ) as mock_range_cls,
        ):
            spans_client.delete_by_time_range(
                project=_PROJECT_ID, start_time=start, end_time=end
            )

        mock_request_cls.assert_called_once_with(mock_range_cls.return_value)
        mock_range_cls.assert_called_once_with(
            delete_by="TIME_RANGE",
            project_id=_PROJECT_ID,
            start_time=start,
            end_time=end,
        )

    def test_delete_whole_days_accepts_utc_midnight_in_other_zone(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_time_range() should accept times that are 00:00 UTC in another zone."""
        plus_two = timezone(timedelta(hours=2))
        with patch("arize._generated.api_client.DeleteSpansRequest"):
            spans_client.delete_by_time_range(
                project=_PROJECT_ID,
                start_time=datetime(2026, 1, 1, 2, tzinfo=plus_two),
                end_time=datetime(2026, 2, 1, 2, tzinfo=plus_two),
            )

        mock_api.delete_spans.assert_called_once()

    @pytest.mark.parametrize(
        ("start_time", "end_time", "match"),
        [
            (
                datetime(2026, 1, 1),
                datetime(2026, 1, 2, tzinfo=timezone.utc),
                "start_time must be timezone-aware",
            ),
            (
                datetime(2026, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 1, 2),
                "end_time must be timezone-aware",
            ),
            (
                datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
                datetime(2026, 1, 2, tzinfo=timezone.utc),
                "start_time must be exactly 00:00 UTC",
            ),
            (
                datetime(2026, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 1, 2, 0, 0, 0, 1, tzinfo=timezone.utc),
                "end_time must be exactly 00:00 UTC",
            ),
            (
                datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=-5))),
                datetime(2026, 1, 2, tzinfo=timezone.utc),
                "start_time must be exactly 00:00 UTC",
            ),
            (
                datetime(2026, 1, 2, tzinfo=timezone.utc),
                datetime(2026, 1, 2, tzinfo=timezone.utc),
                "start_time must be before end_time",
            ),
        ],
    )
    def test_delete_whole_days_rejects_invalid_range(
        self,
        spans_client: SpansClient,
        mock_api: Mock,
        start_time: datetime,
        end_time: datetime,
        match: str,
    ) -> None:
        """delete_by_time_range() should validate the range before sending."""
        with pytest.raises(ValueError, match=match):
            spans_client.delete_by_time_range(
                project=_PROJECT_ID, start_time=start_time, end_time=end_time
            )

        mock_api.delete_spans.assert_not_called()

    def test_delete_whole_days_allows_long_range(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_time_range() should not cap how many days a range covers."""
        with patch("arize._generated.api_client.DeleteSpansRequest"):
            spans_client.delete_by_time_range(
                project=_PROJECT_ID,
                start_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
                end_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )

        mock_api.delete_spans.assert_called_once()

    def test_delete_whole_days_returns_deleted_intervals(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_time_range() should expose the deleted range as one interval."""
        from arize._generated.api_client.models.delete_spans_response import (
            DeleteSpansResponse,
        )

        mock_api.delete_spans.return_value = DeleteSpansResponse.from_dict(
            {
                "completed": True,
                "deleted_span_ids": [],
                "not_deleted_span_ids": [],
                "deleted_intervals": [
                    {
                        "start_time": "2026-01-01T00:00:00Z",
                        "end_time": "2026-01-03T00:00:00Z",
                    }
                ],
            }
        )

        result = spans_client.delete_by_time_range(
            project=_PROJECT_ID,
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2026, 1, 3, tzinfo=timezone.utc),
        )

        assert result.queued_for_deletion_span_ids is None
        assert result.deleted_intervals is not None
        assert len(result.deleted_intervals) == 1
        assert result.deleted_intervals[0].start_time == datetime(
            2026, 1, 1, tzinfo=timezone.utc
        )
        assert result.deleted_intervals[0].end_time == datetime(
            2026, 1, 3, tzinfo=timezone.utc
        )

    @pytest.mark.parametrize(
        ("method", "kwargs", "expected_body"),
        [
            (
                "delete_by_ids",
                {"span_ids": ["span-1"]},
                {
                    "delete_by": "SPAN_IDS",
                    "project_id": _PROJECT_ID,
                    "span_ids": ["span-1"],
                },
            ),
            (
                "delete_by_time_range",
                {
                    "start_time": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "end_time": datetime(2026, 1, 2, tzinfo=timezone.utc),
                },
                {
                    "delete_by": "TIME_RANGE",
                    "project_id": _PROJECT_ID,
                    "start_time": "2026-01-01T00:00:00+00:00",
                    "end_time": "2026-01-02T00:00:00+00:00",
                },
            ),
        ],
        ids=["span_ids", "whole_days"],
    )
    def test_delete_wire_request(
        self,
        mock_sdk_config: Mock,
        method: str,
        kwargs: dict[str, Any],
        expected_body: dict[str, Any],
    ) -> None:
        """Deletes should send no Prefer header and omit unset fields."""
        from arize._generated import api_client as gen

        generated_client = gen.ApiClient(
            gen.Configuration(host="http://localhost")
        )
        client = SpansClient(
            sdk_config=mock_sdk_config,
            generated_client=generated_client,
        )
        response = Mock(
            status=200,
            data=b'{"completed": true, "deleted_span_ids": [],'
            b' "not_deleted_span_ids": []}',
            reason="OK",
        )
        response.getheader.return_value = "application/json"
        response.getheaders.return_value = {"content-type": "application/json"}

        with patch.object(
            generated_client, "call_api", return_value=response
        ) as mock_call_api:
            getattr(client, method)(project=_PROJECT_ID, **kwargs)

        _method, _url, headers, body, *_rest = mock_call_api.call_args.args
        assert "Prefer" not in headers
        assert body == expected_body

    def test_delete_with_project_name_resolves_id(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """delete_by_ids() should resolve a project name to an ID via ProjectsApi."""
        mock_project = Mock()
        mock_project.id = _PROJECT_ID
        mock_project.name = "my-project"
        mock_projects_api = Mock()
        mock_projects_api.list_projects.return_value = Mock(
            projects=[mock_project],
            pagination=Mock(next_cursor=None),
        )
        spans_client._projects_api = mock_projects_api

        with (
            patch(
                "arize._generated.api_client.DeleteSpansRequest"
            ) as mock_request_cls,
            patch(
                "arize._generated.api_client.DeleteSpansByIdsRequest"
            ) as mock_ids_cls,
        ):
            mock_request_cls.return_value = Mock()
            spans_client.delete_by_ids(
                project="my-project",
                space="U3BhY2U6OTA1MDoxSmtS",
                span_ids=["span-1"],
            )

        mock_request_cls.assert_called_once_with(mock_ids_cls.return_value)
        mock_ids_cls.assert_called_once_with(
            delete_by="SPAN_IDS",
            project_id=_PROJECT_ID,
            span_ids=["span-1"],
        )

    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("delete_by_ids", {"span_ids": ["span-1"]}),
            (
                "delete_by_time_range",
                {
                    "start_time": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "end_time": datetime(2026, 1, 2, tzinfo=timezone.utc),
                },
            ),
        ],
    )
    def test_delete_emits_beta_prerelease_warning(
        self,
        spans_client: SpansClient,
        mock_api: Mock,
        caplog: pytest.LogCaptureFixture,
        method: str,
        kwargs: dict[str, Any],
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        with patch("arize._generated.api_client.DeleteSpansRequest"):
            caplog.set_level(logging.WARNING)
            getattr(spans_client, method)(project=_PROJECT_ID, **kwargs)

        assert any(
            "BETA" in r.message and f"spans.{method}" in r.message
            for r in caplog.records
        )


@pytest.mark.unit
class TestSpansClientList:
    """Tests for SpansClient.list()."""

    def test_list_builds_request_with_all_params(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """list() should forward all parameters into ListSpansRequest."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 8, tzinfo=timezone.utc)

        with patch(
            "arize._generated.api_client.ListSpansRequest"
        ) as mock_request_cls:
            mock_body = Mock()
            mock_request_cls.return_value = mock_body

            spans_client.list(
                project=_PROJECT_ID,
                start_time=start,
                end_time=end,
                filter="status_code = 'ERROR'",
                included_columns=["attributes.llm.model_name"],
                truncate_string_length=200,
                limit=50,
                cursor="cursor-abc",
            )

        mock_request_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            start_time=start,
            end_time=end,
            filter="status_code = 'ERROR'",
            included_columns=["attributes.llm.model_name"],
            excluded_columns=None,
            truncate_string_length=200,
        )

    def test_list_calls_api_with_request_and_pagination(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """list() should pass the built request, limit, and cursor to spans_list."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        with patch(
            "arize._generated.api_client.ListSpansRequest"
        ) as mock_request_cls:
            mock_body = Mock()
            mock_request_cls.return_value = mock_body

            spans_client.list(
                project=_PROJECT_ID,
                limit=50,
                cursor="cursor-abc",
            )

        mock_api.list_spans.assert_called_once_with(
            list_spans_request=mock_body,
            limit=50,
            cursor="cursor-abc",
        )

    def test_list_defaults(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """list() should default start_time/end_time/filter to None and limit to 50."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        with patch(
            "arize._generated.api_client.ListSpansRequest"
        ) as mock_request_cls:
            mock_request_cls.return_value = Mock()

            spans_client.list(project=_PROJECT_ID)

        mock_request_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            start_time=None,
            end_time=None,
            filter=None,
            included_columns=None,
            excluded_columns=None,
            truncate_string_length=None,
        )
        mock_api.list_spans.assert_called_once_with(
            list_spans_request=mock_request_cls.return_value,
            limit=50,
            cursor=None,
        )

    def test_list_returns_api_response(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """list() should propagate the return value from spans_list."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        expected = Mock()
        mock_api.list_spans.return_value = expected

        with patch("arize._generated.api_client.ListSpansRequest"):
            result = spans_client.list(project=_PROJECT_ID)

        assert result is expected

    def test_list_emits_beta_prerelease_warning(
        self, spans_client: SpansClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        with patch("arize._generated.api_client.ListSpansRequest"):
            caplog.set_level(logging.WARNING)
            spans_client.list(project=_PROJECT_ID)

        assert any(
            "BETA" in r.message and "spans.list" in r.message
            for r in caplog.records
        )

    def test_list_emits_active_development_warning(
        self, spans_client: SpansClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """list() should log a warning that the endpoint is in active development."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        with patch("arize._generated.api_client.ListSpansRequest"):
            caplog.set_level(logging.WARNING)
            spans_client.list(project=_PROJECT_ID)

        assert any("active development" in r.message for r in caplog.records)

    def test_list_beta_warning_only_on_first_call(
        self, spans_client: SpansClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The BETA prerelease warning should be emitted only on the first call."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        with patch("arize._generated.api_client.ListSpansRequest"):
            caplog.set_level(logging.WARNING)

            spans_client.list(project=_PROJECT_ID)
            beta_count_first = sum(
                1 for r in caplog.records if "BETA" in r.message
            )
            caplog.clear()

            spans_client.list(project=_PROJECT_ID)
            beta_count_second = sum(
                1 for r in caplog.records if "BETA" in r.message
            )

        assert beta_count_first == 1
        assert beta_count_second == 0

    def test_list_with_project_name_resolves_id(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """list() should resolve a project name to an ID via ProjectsApi."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        mock_project = Mock()
        mock_project.id = _PROJECT_ID
        mock_project.name = "my-project"
        mock_projects_api = Mock()
        mock_projects_api.list_projects.return_value = Mock(
            projects=[mock_project],
            pagination=Mock(next_cursor=None),
        )
        spans_client._projects_api = mock_projects_api

        with patch(
            "arize._generated.api_client.ListSpansRequest"
        ) as mock_request_cls:
            mock_request_cls.return_value = Mock()
            spans_client.list(
                project="my-project", space="U3BhY2U6OTA1MDoxSmtS"
            )

        mock_request_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            start_time=None,
            end_time=None,
            filter=None,
            included_columns=None,
            excluded_columns=None,
            truncate_string_length=None,
        )

    def test_list_builds_request_with_excluded_columns(
        self, spans_client: SpansClient
    ) -> None:
        """list() should forward excluded columns into ListSpansRequest."""
        from arize import pre_releases

        pre_releases._WARNED.clear()

        with patch(
            "arize._generated.api_client.ListSpansRequest"
        ) as mock_request_cls:
            mock_request_cls.return_value = Mock()
            spans_client.list(
                project=_PROJECT_ID,
                excluded_columns=["attributes.embedding.vectors"],
            )

        mock_request_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            start_time=None,
            end_time=None,
            filter=None,
            included_columns=None,
            excluded_columns=["attributes.embedding.vectors"],
            truncate_string_length=None,
        )


@pytest.mark.unit
class TestSpansClientAnnotate:
    """Tests for SpansClient.annotate()."""

    @pytest.fixture(autouse=True)
    def _clear_warned(self) -> None:
        from arize import pre_releases

        pre_releases._WARNED.clear()

    def test_annotate_builds_request_and_calls_api(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """annotate() should build an AnnotateSpansRequest and call spans_annotate."""
        from arize._generated.api_client import models

        annotations = [
            models.AnnotateRecordInput(
                record_id="span-1",
                values=[models.AnnotationInput(name="quality", score=0.9)],
            )
        ]

        with patch(
            "arize._generated.api_client.AnnotateSpansRequest"
        ) as mock_body_cls:
            mock_body = Mock()
            mock_body_cls.return_value = mock_body

            spans_client.annotate(
                project=_PROJECT_ID,
                annotations=annotations,
            )

        mock_body_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            annotations=annotations,
            start_time=None,
            end_time=None,
            granularity=None,
        )
        mock_api.annotate_spans.assert_called_once_with(
            annotate_spans_request=mock_body
        )

    def test_annotate_forwards_time_window(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """annotate() should forward start_time and end_time to the request body."""
        from arize._generated.api_client import models

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 31, tzinfo=timezone.utc)

        with patch(
            "arize._generated.api_client.AnnotateSpansRequest"
        ) as mock_body_cls:
            mock_body_cls.return_value = Mock()
            spans_client.annotate(
                project=_PROJECT_ID,
                annotations=[
                    models.AnnotateRecordInput(
                        record_id="span-1",
                        values=[models.AnnotationInput(name="q", score=1.0)],
                    )
                ],
                start_time=start,
                end_time=end,
            )

        mock_body_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            annotations=mock_body_cls.call_args.kwargs["annotations"],
            start_time=start,
            end_time=end,
            granularity=None,
        )

    def test_annotate_returns_none(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """annotate() should return None (HTTP 202)."""
        from arize._generated.api_client import models

        mock_api.annotate_spans.return_value = None

        with patch("arize._generated.api_client.AnnotateSpansRequest"):
            result = spans_client.annotate(
                project=_PROJECT_ID,
                annotations=[
                    models.AnnotateRecordInput(
                        record_id="span-1",
                        values=[models.AnnotationInput(name="q")],
                    )
                ],
            )

        assert result is None

    def test_annotate_with_project_name_resolves_id(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """annotate() should resolve a project name to an ID via ProjectsApi."""
        from arize._generated.api_client import models

        mock_project = Mock()
        mock_project.id = _PROJECT_ID
        mock_project.name = "my-project"
        mock_projects_api = Mock()
        mock_projects_api.list_projects.return_value = Mock(
            projects=[mock_project],
            pagination=Mock(next_cursor=None),
        )
        spans_client._projects_api = mock_projects_api

        with patch(
            "arize._generated.api_client.AnnotateSpansRequest"
        ) as mock_body_cls:
            mock_body_cls.return_value = Mock()
            spans_client.annotate(
                project="my-project",
                space="U3BhY2U6OTA1MDoxSmtS",
                annotations=[
                    models.AnnotateRecordInput(
                        record_id="span-1",
                        values=[models.AnnotationInput(name="q")],
                    )
                ],
            )

        mock_body_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            annotations=mock_body_cls.call_args.kwargs["annotations"],
            start_time=None,
            end_time=None,
            granularity=None,
        )

    def test_annotate_forwards_granularity(
        self, spans_client: SpansClient, mock_api: Mock
    ) -> None:
        """annotate() should forward granularity to the request body."""
        from arize._generated.api_client import models
        from arize.spans.types import RecordGranularity

        with patch(
            "arize._generated.api_client.AnnotateSpansRequest"
        ) as mock_body_cls:
            mock_body_cls.return_value = Mock()
            spans_client.annotate(
                project=_PROJECT_ID,
                annotations=[
                    models.AnnotateRecordInput(
                        record_id="session-1",
                        values=[models.AnnotationInput(name="q", score=1.0)],
                    )
                ],
                granularity=RecordGranularity.SESSION,
            )

        mock_body_cls.assert_called_once_with(
            project_id=_PROJECT_ID,
            annotations=mock_body_cls.call_args.kwargs["annotations"],
            start_time=None,
            end_time=None,
            granularity=RecordGranularity.SESSION,
        )

    def test_annotate_emits_beta_prerelease_warning(
        self,
        spans_client: SpansClient,
        mock_api: Mock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize._generated.api_client import models

        with patch("arize._generated.api_client.AnnotateSpansRequest"):
            caplog.set_level(logging.WARNING)
            spans_client.annotate(
                project=_PROJECT_ID,
                annotations=[
                    models.AnnotateRecordInput(
                        record_id="span-1",
                        values=[models.AnnotationInput(name="q")],
                    )
                ],
            )

        assert any(
            "BETA" in r.message and "spans.annotate" in r.message
            for r in caplog.records
        )


@pytest.mark.unit
class TestSpansClientExportToDfDeprecated:
    """Tests for the @deprecated decorator applied to SpansClient.export_to_df."""

    @pytest.fixture(autouse=True)
    def _clear_warned(self) -> None:
        from arize import deprecated as dep_module

        dep_module._WARNED.clear()

    @pytest.fixture(autouse=True)
    def _mock_flight_stack(self) -> MagicMock:
        """Patch ArizeFlightClient and ArizeExportClient for all tests in this class."""
        import pandas as pd

        mock_flight = MagicMock()
        mock_flight.__enter__ = Mock(return_value=mock_flight)
        mock_flight.__exit__ = Mock(return_value=False)

        mock_exporter = Mock()
        mock_exporter.export_to_df.return_value = pd.DataFrame()

        with (
            patch(
                "arize.spans.client.ArizeFlightClient", return_value=mock_flight
            ),
            patch(
                "arize.spans.client.ArizeExportClient",
                return_value=mock_exporter,
            ),
        ):
            yield

    @pytest.fixture
    def spans_client(self, mock_api: Mock) -> SpansClient:
        """SpansClient with a plain Mock sdk_config that allows all attribute access."""
        sdk_config = Mock()
        sdk_config.api_key = "test_api_key"
        sdk_config.flight_host = "flight.arize.com"
        sdk_config.flight_port = 443
        sdk_config.flight_scheme = "https"
        sdk_config.request_verify = True
        sdk_config.pyarrow_max_chunksize = 1000
        with patch(
            "arize._generated.api_client.SpansApi", return_value=mock_api
        ):
            return SpansClient(sdk_config=sdk_config, generated_client=Mock())

    def _call_export(self, spans_client: SpansClient) -> None:
        spans_client.export_to_df(
            space_id="space-1",
            project_name="my-project",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 8, tzinfo=timezone.utc),
        )


@pytest.mark.unit
class TestSpansClientExportSampleRate:
    """Tests that export methods forward sample_rate to the exporter."""

    def test_export_to_df_forwards_sample_rate(
        self, spans_client: SpansClient, mock_flight_exporter: Mock
    ) -> None:
        spans_client.export_to_df(
            space_id="space-1",
            project_name="my-project",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 8, tzinfo=timezone.utc),
            sample_rate=0.1,
        )
        assert (
            mock_flight_exporter.export_to_df.call_args.kwargs["sample_rate"]
            == 0.1
        )

    def test_export_to_parquet_forwards_sample_rate(
        self,
        spans_client: SpansClient,
        mock_flight_exporter: Mock,
        tmp_path: Path,
    ) -> None:
        spans_client.export_to_parquet(
            path=str(tmp_path / "out.parquet"),
            space_id="space-1",
            project_name="my-project",
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 8, tzinfo=timezone.utc),
            sample_rate=0.25,
        )
        assert (
            mock_flight_exporter.export_to_parquet.call_args.kwargs[
                "sample_rate"
            ]
            == 0.25
        )


@pytest.mark.unit
class TestSpansClientLogWithEvals:
    """Tests for SpansClient.log() with an evals_dataframe."""

    @pytest.fixture
    def spans_client(
        self, mock_sdk_config: Mock, mock_api: Mock
    ) -> SpansClient:
        """Provide a SpansClient with mocked internals and required config attrs."""
        mock_sdk_config.files_url = "https://files.arize.com"
        mock_sdk_config.request_verify = True
        mock_sdk_config.pyarrow_max_chunksize = 1000
        mock_sdk_config.headers = {"Authorization": "Bearer test_api_key"}
        with patch(
            "arize._generated.api_client.SpansApi", return_value=mock_api
        ):
            return SpansClient(
                sdk_config=mock_sdk_config,
                generated_client=Mock(),
            )

    @staticmethod
    def _make_spans_df() -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "context.span_id": "span-000000001",
                    "context.trace_id": "trace-00000001",
                    "name": "llm_call",
                    "span_kind": "LLM",
                    "start_time": "2024-01-15T10:00:00.000000+00:00",
                    "end_time": "2024-01-15T10:00:02.000000+00:00",
                    "attributes.llm.model_name": "gpt-4",
                },
            ]
        )

    @staticmethod
    def _make_evals_df() -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "context.span_id": "span-000000001",
                    "eval.Correctness.label": "correct",
                    "eval.Correctness.score": 1.0,
                },
            ]
        )

    def test_log_with_evals_does_not_raise_value_error(
        self, spans_client: SpansClient
    ) -> None:
        """log() with evals_dataframe should not raise ValueError from DataFrame truth checks."""
        with patch("arize.spans.client.post_arrow_table", return_value=Mock()):
            spans_client.log(
                space_id="space-1",
                project_name="my-project",
                dataframe=self._make_spans_df(),
                evals_dataframe=self._make_evals_df(),
            )

    def test_log_preserves_custom_attribute_columns(
        self, spans_client: SpansClient
    ) -> None:
        df = self._make_spans_df()
        df["attributes.test"] = ["value_0"]
        df["attributes.custom.numeric"] = [1.5]

        with patch(
            "arize.spans.client.post_arrow_table", return_value=Mock()
        ) as mock_post:
            spans_client.log(
                space_id="space-1",
                project_name="my-project",
                dataframe=df,
            )

        sent_columns = mock_post.call_args.kwargs["pa_table"].column_names
        assert "attributes.test" in sent_columns, (
            f"Custom 'attributes.test' was dropped before send. "
            f"Got columns: {sorted(sent_columns)}"
        )
        assert "attributes.custom.numeric" in sent_columns

    def test_log_drops_non_attribute_extraneous_columns(
        self, spans_client: SpansClient
    ) -> None:
        df = self._make_spans_df()
        df["random_column"] = ["x"]

        with patch(
            "arize.spans.client.post_arrow_table", return_value=Mock()
        ) as mock_post:
            spans_client.log(
                space_id="space-1",
                project_name="my-project",
                dataframe=df,
            )

        sent_columns = mock_post.call_args.kwargs["pa_table"].column_names
        assert "random_column" not in sent_columns


@pytest.mark.unit
class TestListSpansResponseSpanKinds:
    """Tests that list responses deserialize every OpenInference span kind."""

    @staticmethod
    def _response_json(kind: str) -> str:
        import json

        return json.dumps(
            {
                "spans": [
                    {
                        "name": "TypeSafeClient",
                        "context": {
                            "span_id": "8b12af6a725fb53e",
                            "trace_id": "0aef55a38085242f04ca84cc1c61fa3f",
                        },
                        "kind": kind,
                        "start_time": "2026-10-06T23:52:30.218803Z",
                        "end_time": "2026-10-06T23:52:30.489060Z",
                        "status_code": "OK",
                    }
                ],
                "pagination": {"has_more": False},
            }
        )

    def test_decision_span_kind_deserializes(self) -> None:
        """A DECISION span must not fail the whole list response (#89877)."""
        from arize._generated.api_client.models.list_spans_response import (
            ListSpansResponse,
        )
        from arize._generated.api_client.models.span_kind import SpanKind

        response = ListSpansResponse.from_json(self._response_json("DECISION"))

        assert response is not None
        assert response.spans[0].kind is SpanKind.DECISION


@pytest.mark.unit
class TestSpansClientCertificate:
    """HTTP span and evaluation uploads present the client certificate."""

    CERT_PAIR = ("/certs/client.crt", "/certs/client.key")

    @pytest.fixture(autouse=True)
    def _http_config(self, mock_sdk_config: Mock) -> None:
        mock_sdk_config.files_url = "https://files.arize.com"
        mock_sdk_config.request_verify = True
        mock_sdk_config.pyarrow_max_chunksize = 1000
        mock_sdk_config.headers = {"Authorization": "Bearer test_api_key"}
        mock_sdk_config.client_cert_pair = self.CERT_PAIR

    def test_log_passes_client_cert(self, spans_client: SpansClient) -> None:
        with patch(
            "arize.spans.client.post_arrow_table", return_value=Mock()
        ) as mock_post:
            spans_client.log(
                space_id="space-1",
                project_name="my-project",
                dataframe=TestSpansClientLogWithEvals._make_spans_df(),
            )

        assert mock_post.call_args.kwargs["cert"] == self.CERT_PAIR

    def test_update_evaluations_http_passes_client_cert(
        self, spans_client: SpansClient
    ) -> None:
        with patch(
            "arize.spans.client.post_arrow_table", return_value=Mock()
        ) as mock_post:
            spans_client.update_evaluations(
                space_id="space-1",
                project_name="my-project",
                dataframe=TestSpansClientLogWithEvals._make_evals_df(),
                force_http=True,
            )

        assert mock_post.call_args.kwargs["cert"] == self.CERT_PAIR


@pytest.mark.unit
class TestSpansClientRequestsVerify:
    """HTTP span and evaluation uploads verify against ssl_ca_cert."""

    @staticmethod
    def _client(config_kwargs: dict) -> SpansClient:
        config = SDKConfiguration(api_key="test_key", **config_kwargs)
        with patch("arize._generated.api_client.SpansApi"):
            return SpansClient(sdk_config=config, generated_client=Mock())

    def test_log_verify(
        self, requests_verify_case: tuple[dict[str, Any], bool | str]
    ) -> None:
        config_kwargs, expected = requests_verify_case
        client = self._client(config_kwargs)

        with patch(
            "arize.spans.client.post_arrow_table", return_value=Mock()
        ) as mock_post:
            client.log(
                space_id="space-1",
                project_name="my-project",
                dataframe=TestSpansClientLogWithEvals._make_spans_df(),
            )

        assert mock_post.call_args.kwargs["verify"] == expected

    def test_update_evaluations_http_verify(
        self, requests_verify_case: tuple[dict[str, Any], bool | str]
    ) -> None:
        config_kwargs, expected = requests_verify_case
        client = self._client(config_kwargs)

        with patch(
            "arize.spans.client.post_arrow_table", return_value=Mock()
        ) as mock_post:
            client.update_evaluations(
                space_id="space-1",
                project_name="my-project",
                dataframe=TestSpansClientLogWithEvals._make_evals_df(),
                force_http=True,
            )

        assert mock_post.call_args.kwargs["verify"] == expected
