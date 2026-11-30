"""Unit tests for src/arize/dashboards/client.py."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import pytest

from arize._generated.api_client import (
    CreateDashboardRequest,
    CreateDashboardWidgetRequest,
    CreateTextWidgetRequest,
    DashboardStatus,
    UpdateDashboardRequest,
    UpdateDashboardWidgetRequest,
    UpdateTextWidgetRequest,
    WidgetCreationStatus,
    WidgetType,
)
from arize.dashboards.client import DashboardsClient

_SPACE_ID = "U3BhY2U6OTA1MDoxSmtS"


@pytest.fixture
def mock_api() -> Mock:
    """Provide a mock DashboardsApi instance."""
    return Mock()


@pytest.fixture
def dashboards_client(
    mock_sdk_config: Mock, mock_api: Mock
) -> DashboardsClient:
    """Provide a DashboardsClient with mocked internals."""
    with patch(
        "arize._generated.api_client.DashboardsApi", return_value=mock_api
    ):
        return DashboardsClient(
            sdk_config=mock_sdk_config,
            generated_client=Mock(),
        )


def _assert_prerelease_warning(
    caplog: pytest.LogCaptureFixture, stage: str, key: str
) -> None:
    assert any(
        stage in record.message and key in record.message
        for record in caplog.records
    )


@pytest.mark.unit
class TestDashboardsClientInit:
    """Tests for DashboardsClient.__init__()."""

    def test_stores_sdk_config(
        self, mock_sdk_config: Mock, mock_api: Mock
    ) -> None:
        """Constructor should store sdk_config on the instance."""
        with patch(
            "arize._generated.api_client.DashboardsApi", return_value=mock_api
        ):
            client = DashboardsClient(
                sdk_config=mock_sdk_config, generated_client=Mock()
            )
        assert client._sdk_config is mock_sdk_config

    def test_creates_dashboards_api_with_generated_client(
        self, mock_sdk_config: Mock
    ) -> None:
        """Constructor should pass generated_client to DashboardsApi."""
        generated_client = Mock()
        with patch("arize._generated.api_client.DashboardsApi") as api_cls:
            DashboardsClient(
                sdk_config=mock_sdk_config, generated_client=generated_client
            )
        api_cls.assert_called_once_with(generated_client)


@pytest.mark.unit
class TestDashboardsClientList:
    """Tests for DashboardsClient.list()."""

    def test_list_defaults(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """list() should default filters to None and limit to 50."""
        dashboards_client.list()

        mock_api.list_dashboards.assert_called_once_with(
            space_id=None,
            space_name=None,
            name=None,
            status=None,
            sort_column=None,
            sort_dir=None,
            limit=50,
            cursor=None,
        )

    def test_list_with_all_params_and_space_id(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """list() should forward all params and treat an ID as space_id."""
        dashboards_client.list(
            name="prod",
            space=_SPACE_ID,
            status=DashboardStatus.INACTIVE,
            sort_column="CREATED_AT",
            sort_dir="DESC",
            limit=10,
            cursor="abc",
        )

        mock_api.list_dashboards.assert_called_once_with(
            space_id=_SPACE_ID,
            space_name=None,
            name="prod",
            status="INACTIVE",
            sort_column="CREATED_AT",
            sort_dir="DESC",
            limit=10,
            cursor="abc",
        )

    def test_list_with_space_name_uses_name_filter(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """list() should treat a non-ID space as a space name filter."""
        dashboards_client.list(space="my-space")

        kwargs = mock_api.list_dashboards.call_args.kwargs
        assert kwargs["space_id"] is None
        assert kwargs["space_name"] == "my-space"

    def test_list_returns_api_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """list() should return the generated API response."""
        expected = Mock()
        mock_api.list_dashboards.return_value = expected

        assert dashboards_client.list() is expected

    def test_list_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.list()

        _assert_prerelease_warning(caplog, "BETA", "dashboards.list")


@pytest.mark.unit
class TestDashboardsClientCreate:
    """Tests for DashboardsClient.create()."""

    def test_create_builds_request_and_calls_api(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """create() should build a CreateDashboardRequest with the space ID."""
        dashboards_client.create(name="Overview", space=_SPACE_ID)

        body = mock_api.create_dashboard.call_args.kwargs[
            "create_dashboard_request"
        ]
        assert isinstance(body, CreateDashboardRequest)
        assert body.name == "Overview"
        assert body.space_id == _SPACE_ID
        assert body.timezone is None

    def test_create_with_all_params(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """create() should forward optional time settings."""
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 8, tzinfo=timezone.utc)

        dashboards_client.create(
            name="Overview",
            space=_SPACE_ID,
            timezone="America/Los_Angeles",
            start_time=start,
            end_time=end,
            time_series_data_granularity="hour",
            time_range_key="custom",
        )

        body = mock_api.create_dashboard.call_args.kwargs[
            "create_dashboard_request"
        ]
        assert body.timezone == "America/Los_Angeles"
        assert body.start_time == start
        assert body.end_time == end
        assert body.time_series_data_granularity == "hour"
        assert body.time_range_key == "custom"

    def test_create_with_space_name_resolves_to_id(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """create() should resolve a space name via _find_space_id."""
        with patch(
            "arize.dashboards.client._find_space_id",
            return_value="resolved-space-id",
        ) as mock_resolve:
            dashboards_client.create(name="Overview", space="my-space")

        mock_resolve.assert_called_once_with(
            dashboards_client._spaces_api, "my-space"
        )
        body = mock_api.create_dashboard.call_args.kwargs[
            "create_dashboard_request"
        ]
        assert body.space_id == "resolved-space-id"

    def test_create_returns_api_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """create() should return the generated API response."""
        expected = Mock()
        mock_api.create_dashboard.return_value = expected

        result = dashboards_client.create(name="Overview", space=_SPACE_ID)

        assert result is expected

    def test_create_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.create(name="Overview", space=_SPACE_ID)

        _assert_prerelease_warning(caplog, "BETA", "dashboards.create")


@pytest.mark.unit
class TestDashboardsClientGet:
    """Tests for DashboardsClient.get()."""

    def test_get_calls_api_and_returns_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """get() should pass dashboard_id and return the response."""
        expected = Mock()
        mock_api.get_dashboard.return_value = expected

        result = dashboards_client.get(dashboard_id="dash-1")

        mock_api.get_dashboard.assert_called_once_with(dashboard_id="dash-1")
        assert result is expected

    def test_get_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.get(dashboard_id="dash-1")

        _assert_prerelease_warning(caplog, "BETA", "dashboards.get")


@pytest.mark.unit
class TestDashboardsClientUpdate:
    """Tests for DashboardsClient.update()."""

    def test_update_raises_when_no_fields_provided(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update() should raise when nothing is provided."""
        with pytest.raises(
            ValueError, match="At least one field to update must be provided"
        ):
            dashboards_client.update(dashboard_id="dash-1")

        mock_api.update_dashboard.assert_not_called()

    def test_update_sends_only_provided_fields(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update() should send only the fields that were passed."""
        dashboards_client.update(dashboard_id="dash-1", name="New name")

        kwargs = mock_api.update_dashboard.call_args.kwargs
        assert kwargs["dashboard_id"] == "dash-1"
        body = kwargs["update_dashboard_request"]
        assert isinstance(body, UpdateDashboardRequest)
        assert body.to_dict() == {"name": "New name"}

    def test_update_none_clears_nullable_fields(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update() should send explicit nulls for nullable fields set to None."""
        dashboards_client.update(
            dashboard_id="dash-1",
            timezone=None,
            start_time=None,
            end_time=None,
            time_series_data_granularity=None,
        )

        body = mock_api.update_dashboard.call_args.kwargs[
            "update_dashboard_request"
        ]
        assert body.to_dict() == {
            "timezone": None,
            "start_time": None,
            "end_time": None,
            "time_series_data_granularity": None,
        }

    def test_update_with_all_params(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update() should forward all provided fields."""
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 8, tzinfo=timezone.utc)

        dashboards_client.update(
            dashboard_id="dash-1",
            name="Renamed",
            timezone="UTC",
            start_time=start,
            end_time=end,
            time_series_data_granularity="day",
            time_range_key="custom",
        )

        body = mock_api.update_dashboard.call_args.kwargs[
            "update_dashboard_request"
        ]
        assert body.name == "Renamed"
        assert body.timezone == "UTC"
        assert body.start_time == start
        assert body.end_time == end
        assert body.time_series_data_granularity == "day"
        assert body.time_range_key == "custom"

    def test_update_returns_api_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update() should return the generated API response."""
        expected = Mock()
        mock_api.update_dashboard.return_value = expected

        result = dashboards_client.update(dashboard_id="dash-1", name="x")

        assert result is expected

    def test_update_emits_alpha_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the ALPHA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.update(dashboard_id="dash-1", name="x")

        _assert_prerelease_warning(caplog, "ALPHA", "dashboards.update")


@pytest.mark.unit
class TestDashboardsClientDelete:
    """Tests for DashboardsClient.delete()."""

    def test_delete_calls_api_and_returns_none(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """delete() should pass dashboard_id and return None."""
        mock_api.delete_dashboard.return_value = None

        result = dashboards_client.delete(dashboard_id="dash-1")

        mock_api.delete_dashboard.assert_called_once_with(dashboard_id="dash-1")
        assert result is None

    def test_delete_propagates_api_errors(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """delete() should not swallow API exceptions."""
        mock_api.delete_dashboard.side_effect = RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            dashboards_client.delete(dashboard_id="dash-1")

    def test_delete_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.delete(dashboard_id="dash-1")

        _assert_prerelease_warning(caplog, "BETA", "dashboards.delete")


@pytest.mark.unit
class TestDashboardsClientListWidgets:
    """Tests for DashboardsClient.list_widgets()."""

    def test_list_widgets_defaults(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """list_widgets() should default filters to None and limit to 50."""
        dashboards_client.list_widgets(dashboard_id="dash-1")

        mock_api.list_dashboard_widgets.assert_called_once_with(
            dashboard_id="dash-1",
            type=None,
            creation_status=None,
            limit=50,
            cursor=None,
        )

    def test_list_widgets_with_all_params(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """list_widgets() should forward all params."""
        dashboards_client.list_widgets(
            dashboard_id="dash-1",
            widget_type=WidgetType.TEXT,
            creation_status=WidgetCreationStatus.DRAFT,
            limit=5,
            cursor="abc",
        )

        mock_api.list_dashboard_widgets.assert_called_once_with(
            dashboard_id="dash-1",
            type=WidgetType.TEXT,
            creation_status=WidgetCreationStatus.DRAFT,
            limit=5,
            cursor="abc",
        )

    def test_list_widgets_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.list_widgets(dashboard_id="dash-1")

        _assert_prerelease_warning(caplog, "BETA", "dashboards.list_widgets")


@pytest.mark.unit
class TestDashboardsClientCreateWidget:
    """Tests for DashboardsClient.create_widget()."""

    def test_create_widget_wraps_request_and_unwraps_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """create_widget() should wrap the request and unwrap the response."""
        request = CreateTextWidgetRequest(
            type="TEXT", title="Notes", content="hello"
        )
        inner = Mock()
        mock_api.create_dashboard_widget.return_value = Mock(
            actual_instance=inner
        )

        result = dashboards_client.create_widget(
            dashboard_id="dash-1", widget=request
        )

        kwargs = mock_api.create_dashboard_widget.call_args.kwargs
        assert kwargs["dashboard_id"] == "dash-1"
        body = kwargs["create_dashboard_widget_request"]
        assert isinstance(body, CreateDashboardWidgetRequest)
        assert body.actual_instance is request
        assert result is inner

    def test_create_widget_raises_when_response_unresolved(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """create_widget() should raise if the response wrapper is empty."""
        mock_api.create_dashboard_widget.return_value = Mock(
            actual_instance=None
        )

        with pytest.raises(RuntimeError, match="actual_instance=None"):
            dashboards_client.create_widget(
                dashboard_id="dash-1",
                widget=CreateTextWidgetRequest(
                    type="TEXT", title="Notes", content="Body"
                ),
            )

    def test_create_widget_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.create_widget(
            dashboard_id="dash-1",
            widget=CreateTextWidgetRequest(
                type="TEXT", title="Notes", content="Body"
            ),
        )

        _assert_prerelease_warning(caplog, "BETA", "dashboards.create_widget")


@pytest.mark.unit
class TestDashboardsClientGetWidget:
    """Tests for DashboardsClient.get_widget()."""

    def test_get_widget_unwraps_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """get_widget() should pass IDs and unwrap the oneOf response."""
        inner = Mock()
        mock_api.get_dashboard_widget.return_value = Mock(actual_instance=inner)

        result = dashboards_client.get_widget(
            dashboard_id="dash-1", widget_id="w-1"
        )

        mock_api.get_dashboard_widget.assert_called_once_with(
            dashboard_id="dash-1", widget_id="w-1"
        )
        assert result is inner

    def test_get_widget_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.get_widget(dashboard_id="dash-1", widget_id="w-1")

        _assert_prerelease_warning(caplog, "BETA", "dashboards.get_widget")


@pytest.mark.unit
class TestDashboardsClientUpdateWidget:
    """Tests for DashboardsClient.update_widget()."""

    def test_update_widget_wraps_request_and_unwraps_response(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update_widget() should wrap the request and unwrap the response."""
        request = UpdateTextWidgetRequest(title="Renamed")
        inner = Mock()
        mock_api.update_dashboard_widget.return_value = Mock(
            actual_instance=inner
        )

        result = dashboards_client.update_widget(
            dashboard_id="dash-1", widget_id="w-1", widget=request
        )

        kwargs = mock_api.update_dashboard_widget.call_args.kwargs
        assert kwargs["dashboard_id"] == "dash-1"
        assert kwargs["widget_id"] == "w-1"
        body = kwargs["update_dashboard_widget_request"]
        assert isinstance(body, UpdateDashboardWidgetRequest)
        assert body.actual_instance is request
        assert result is inner

    def test_update_widget_propagates_api_errors(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """update_widget() should not swallow API exceptions."""
        mock_api.update_dashboard_widget.side_effect = RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            dashboards_client.update_widget(
                dashboard_id="dash-1",
                widget_id="w-1",
                widget=UpdateTextWidgetRequest(title="Renamed"),
            )

    def test_update_widget_emits_alpha_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the ALPHA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.update_widget(
            dashboard_id="dash-1",
            widget_id="w-1",
            widget=UpdateTextWidgetRequest(title="Renamed"),
        )

        _assert_prerelease_warning(caplog, "ALPHA", "dashboards.update_widget")


@pytest.mark.unit
class TestDashboardsClientDeleteWidget:
    """Tests for DashboardsClient.delete_widget()."""

    def test_delete_widget_calls_api_and_returns_none(
        self, dashboards_client: DashboardsClient, mock_api: Mock
    ) -> None:
        """delete_widget() should pass IDs and return None."""
        mock_api.delete_dashboard_widget.return_value = None

        result = dashboards_client.delete_widget(
            dashboard_id="dash-1", widget_id="w-1"
        )

        mock_api.delete_dashboard_widget.assert_called_once_with(
            dashboard_id="dash-1", widget_id="w-1"
        )
        assert result is None

    def test_delete_widget_emits_beta_prerelease_warning(
        self,
        dashboards_client: DashboardsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        dashboards_client.delete_widget(dashboard_id="dash-1", widget_id="w-1")

        _assert_prerelease_warning(caplog, "BETA", "dashboards.delete_widget")
