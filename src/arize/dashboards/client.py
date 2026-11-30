"""Client implementation for managing dashboards in the Arize platform."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from arize._utils import unwrap_oneof
from arize.constants.config import DEFAULT_LIST_LIMIT
from arize.pre_releases import ReleaseStage, prerelease_endpoint
from arize.utils.resolve import _find_space_id, _resolve_resource
from arize.utils.unset import _UNSET, UNSET, is_provided

if TYPE_CHECKING:
    from datetime import datetime

    from arize._generated.api_client.api_client import ApiClient
    from arize.config import SDKConfiguration
    from arize.dashboards.types import (
        CreateWidgetRequest,
        Dashboard,
        DashboardStatus,
        DashboardWidget,
        ListDashboardsResponse,
        ListDashboardWidgetsResponse,
        UpdateWidgetRequest,
        WidgetCreationStatus,
        WidgetType,
    )

logger = logging.getLogger(__name__)


class DashboardsClient:
    """Client for managing Arize dashboards and dashboard widgets.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.

    The dashboards client is a thin wrapper around the generated REST API
    client, using the shared generated API client owned by
    :class:`arize.config.SDKConfiguration`.
    """

    def __init__(
        self, *, sdk_config: SDKConfiguration, generated_client: ApiClient
    ) -> None:
        """
        Args:
            sdk_config: Resolved SDK configuration.
            generated_client: Shared generated API client instance.
        """  # noqa: D205, D212
        self._sdk_config = sdk_config

        from arize._generated import api_client as gen

        self._api = gen.DashboardsApi(generated_client)
        self._spaces_api = gen.SpacesApi(generated_client)

    @prerelease_endpoint(key="dashboards.list", stage=ReleaseStage.BETA)
    def list(
        self,
        *,
        name: str | None = None,
        space: str | None = None,
        status: DashboardStatus | None = None,
        sort_column: Literal["NAME", "CREATED_AT"] | None = None,
        sort_dir: Literal["ASC", "DESC"] | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListDashboardsResponse:
        """List dashboards the user has access to.

        This endpoint supports cursor-based pagination. Dashboards are returned
        with their tags but without their widgets; use :meth:`get` or
        :meth:`list_widgets` to retrieve widgets.

        Args:
            name: Optional case-insensitive substring filter on the dashboard
                name.
            space: Optional space filter. If the value is a base64-encoded
                resource ID it is treated as a space ID; otherwise it is used as
                a case-insensitive substring filter on the space name.
            status: Optional status filter (``DashboardStatus.ACTIVE`` or
                ``DashboardStatus.INACTIVE``). Defaults to active dashboards on
                the server side when omitted.
            sort_column: Optional column to sort by (``"NAME"`` or
                ``"CREATED_AT"``).
            sort_dir: Optional sort direction (``"ASC"`` or ``"DESC"``).
            limit: Maximum number of dashboards to return. The server may
                enforce an upper bound.
            cursor: Opaque pagination cursor from a previous response.

        Returns:
            A paginated dashboard list response from the Arize REST API.

        Raises:
            ApiException: If the API request fails.
        """
        resolved_space = _resolve_resource(space)
        return self._api.list_dashboards(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=name,
            status=status.value if status is not None else None,
            sort_column=sort_column,
            sort_dir=sort_dir,
            limit=limit,
            cursor=cursor,
        )

    @prerelease_endpoint(key="dashboards.create", stage=ReleaseStage.BETA)
    def create(
        self,
        *,
        name: str,
        space: str,
        timezone: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        time_series_data_granularity: str | None = None,
        time_range_key: str | None = None,
    ) -> Dashboard:
        """Create an empty dashboard in a space.

        New dashboards start active. Add widgets with :meth:`create_widget`.

        Args:
            name: Dashboard name (1 to 255 characters after trimming).
            space: Space ID or name to create the dashboard in.
            timezone: Optional timezone used to display dashboard data.
            start_time: Optional start of the default time range. Required when
                ``time_range_key`` is ``"custom"``.
            end_time: Optional end of the default time range. Required when
                ``time_range_key`` is ``"custom"``, and must not be earlier
                than ``start_time``.
            time_series_data_granularity: Optional granularity used to display
                time series data.
            time_range_key: Optional default time range. One of ``"15m"``,
                ``"1h"``, ``"12h"``, ``"1d"``, ``"7d"``, ``"14d"``, ``"1mo"``,
                ``"3mo"``, ``"6mo"``, or ``"custom"``.

        Returns:
            The created dashboard object.

        Raises:
            ApiException: If the API request fails (for example, due to
                invalid input or insufficient permissions).
        """
        space_id = _find_space_id(self._spaces_api, space)

        from arize._generated import api_client as gen

        body = gen.CreateDashboardRequest(
            space_id=space_id,
            name=name,
            timezone=timezone,
            start_time=start_time,
            end_time=end_time,
            time_series_data_granularity=time_series_data_granularity,
            time_range_key=time_range_key,
        )
        return self._api.create_dashboard(create_dashboard_request=body)

    @prerelease_endpoint(key="dashboards.get", stage=ReleaseStage.BETA)
    def get(self, *, dashboard_id: str) -> Dashboard:
        """Get a dashboard by ID.

        The dashboard includes its tags and published widget summaries.

        Args:
            dashboard_id: ID of the dashboard to retrieve.

        Returns:
            The dashboard object.

        Raises:
            ApiException: If the API request fails (for example, dashboard
                not found or insufficient permissions).
        """
        return self._api.get_dashboard(dashboard_id=dashboard_id)

    @prerelease_endpoint(key="dashboards.update", stage=ReleaseStage.ALPHA)
    def update(
        self,
        *,
        dashboard_id: str,
        name: str | UNSET = _UNSET,
        timezone: str | None | UNSET = _UNSET,
        start_time: datetime | None | UNSET = _UNSET,
        end_time: datetime | None | UNSET = _UNSET,
        time_series_data_granularity: str | None | UNSET = _UNSET,
        time_range_key: str | UNSET = _UNSET,
    ) -> Dashboard:
        """Update a dashboard's name and time settings.

        Only fields you pass are sent to the server. Omitted fields are left
        unchanged; pass ``None`` for ``timezone``, ``start_time``,
        ``end_time``, or ``time_series_data_granularity`` to clear it.
        ``time_range_key`` cannot be cleared; it can only be set to a new
        value, and a ``None`` value is not sent.

        Args:
            dashboard_id: ID of the dashboard to update.
            name: Updated dashboard name (1 to 255 characters after trimming).
            timezone: Updated timezone. Pass ``None`` to clear it.
            start_time: Updated start of the default time range. Pass ``None``
                to clear it. Required when the resulting ``time_range_key`` is
                ``"custom"``.
            end_time: Updated end of the default time range. Pass ``None`` to
                clear it. Required when the resulting ``time_range_key`` is
                ``"custom"``, and must not be earlier than ``start_time``.
            time_series_data_granularity: Updated granularity used to display
                time series data. Pass ``None`` to clear it.
            time_range_key: Updated default time range. One of ``"15m"``,
                ``"1h"``, ``"12h"``, ``"1d"``, ``"7d"``, ``"14d"``, ``"1mo"``,
                ``"3mo"``, ``"6mo"``, or ``"custom"``. Unlike the other time
                fields, it cannot be cleared: ``None`` is not a valid value
                and is not sent.

        Returns:
            The updated dashboard object.

        Raises:
            ValueError: If no field to update is provided.
            ApiException: If the API request fails (for example, dashboard
                not found or insufficient permissions).
        """
        kwargs: dict[str, Any] = {}
        if is_provided(name):
            kwargs["name"] = name
        if is_provided(timezone):
            kwargs["timezone"] = timezone
        if is_provided(start_time):
            kwargs["start_time"] = start_time
        if is_provided(end_time):
            kwargs["end_time"] = end_time
        if is_provided(time_series_data_granularity):
            kwargs["time_series_data_granularity"] = (
                time_series_data_granularity
            )
        if is_provided(time_range_key):
            kwargs["time_range_key"] = time_range_key

        if not kwargs:
            raise ValueError("At least one field to update must be provided")

        from arize._generated import api_client as gen

        body = gen.UpdateDashboardRequest(**kwargs)
        return self._api.update_dashboard(
            dashboard_id=dashboard_id, update_dashboard_request=body
        )

    @prerelease_endpoint(key="dashboards.delete", stage=ReleaseStage.BETA)
    def delete(self, *, dashboard_id: str) -> None:
        """Delete a dashboard by ID.

        The dashboard and its widgets are no longer available through the API.
        This operation is irreversible.

        Args:
            dashboard_id: ID of the dashboard to delete.

        Returns:
            None

        Raises:
            ApiException: If the API request fails (for example, dashboard
                not found or insufficient permissions).
        """
        return self._api.delete_dashboard(dashboard_id=dashboard_id)

    @prerelease_endpoint(key="dashboards.list_widgets", stage=ReleaseStage.BETA)
    def list_widgets(
        self,
        *,
        dashboard_id: str,
        widget_type: WidgetType | None = None,
        creation_status: WidgetCreationStatus | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListDashboardWidgetsResponse:
        """List the widgets on a dashboard as summaries.

        This endpoint supports cursor-based pagination. Use :meth:`get_widget`
        to retrieve a widget's full configuration. Only published widgets are
        returned by default.

        Args:
            dashboard_id: ID of the dashboard whose widgets to list.
            widget_type: Optional widget type filter (for example
                ``WidgetType.LINE_CHART``).
            creation_status: Optional creation status filter
                (``WidgetCreationStatus.DRAFT`` or
                ``WidgetCreationStatus.PUBLISHED``). Defaults to published
                widgets on the server side when omitted.
            limit: Maximum number of widgets to return. The server may enforce
                an upper bound.
            cursor: Opaque pagination cursor from a previous response.

        Returns:
            A paginated widget summary list response from the Arize REST API.

        Raises:
            ApiException: If the API request fails.
        """
        return self._api.list_dashboard_widgets(
            dashboard_id=dashboard_id,
            type=widget_type,
            creation_status=creation_status,
            limit=limit,
            cursor=cursor,
        )

    @prerelease_endpoint(
        key="dashboards.create_widget", stage=ReleaseStage.BETA
    )
    def create_widget(
        self,
        *,
        dashboard_id: str,
        widget: CreateWidgetRequest,
    ) -> DashboardWidget:
        """Create a widget on a dashboard.

        If ``grid_position`` is omitted on the widget request, the next
        available position is assigned. New widgets are published by default.

        Args:
            dashboard_id: ID of the dashboard to add the widget to.
            widget: Widget configuration. Pass the request model matching the
                widget type, for example :class:`CreateTextWidgetRequest` or
                :class:`CreateLineChartWidgetRequest`. Nested request types
                and an experiment chart example are in
                :mod:`arize.dashboards.types`.

        Returns:
            The created widget, as the concrete widget model for its type.

        Raises:
            ApiException: If the API request fails (for example, invalid
                widget configuration or insufficient permissions).
        """
        from arize._generated import api_client as gen

        body = gen.CreateDashboardWidgetRequest(widget)
        return unwrap_oneof(
            self._api.create_dashboard_widget(
                dashboard_id=dashboard_id,
                create_dashboard_widget_request=body,
            )
        )  # type: ignore[return-value]

    @prerelease_endpoint(key="dashboards.get_widget", stage=ReleaseStage.BETA)
    def get_widget(
        self, *, dashboard_id: str, widget_id: str
    ) -> DashboardWidget:
        """Get a widget, including its saved configuration.

        Draft and published widgets can be read.

        Args:
            dashboard_id: ID of the dashboard the widget belongs to.
            widget_id: ID of the widget to retrieve.

        Returns:
            The widget, as the concrete widget model for its type.

        Raises:
            ApiException: If the API request fails (for example, widget not
                found or insufficient permissions).
        """
        return unwrap_oneof(
            self._api.get_dashboard_widget(
                dashboard_id=dashboard_id, widget_id=widget_id
            )
        )  # type: ignore[return-value]

    @prerelease_endpoint(
        key="dashboards.update_widget", stage=ReleaseStage.ALPHA
    )
    def update_widget(
        self,
        *,
        dashboard_id: str,
        widget_id: str,
        widget: UpdateWidgetRequest,
    ) -> DashboardWidget:
        """Update a draft or published widget.

        Omitted fields on the request keep their current values. Supplied
        arrays and nested configurations replace the existing values in full.
        The widget's saved type determines which fields are accepted.

        Args:
            dashboard_id: ID of the dashboard the widget belongs to.
            widget_id: ID of the widget to update.
            widget: Partial widget settings. Pass the request model matching
                the widget's type, for example :class:`UpdateTextWidgetRequest`
                or :class:`UpdateLineChartWidgetRequest`. Nested request types
                and an experiment chart example are in
                :mod:`arize.dashboards.types`.

        Returns:
            The complete updated widget, as the concrete widget model for its
            type.

        Raises:
            ApiException: If the API request fails (for example, a field that
                does not belong to the widget's type, widget not found, or
                insufficient permissions).
        """
        from arize._generated import api_client as gen

        body = gen.UpdateDashboardWidgetRequest(widget)
        return unwrap_oneof(
            self._api.update_dashboard_widget(
                dashboard_id=dashboard_id,
                widget_id=widget_id,
                update_dashboard_widget_request=body,
            )
        )  # type: ignore[return-value]

    @prerelease_endpoint(
        key="dashboards.delete_widget", stage=ReleaseStage.BETA
    )
    def delete_widget(self, *, dashboard_id: str, widget_id: str) -> None:
        """Delete a draft or published widget from its dashboard.

        Args:
            dashboard_id: ID of the dashboard the widget belongs to.
            widget_id: ID of the widget to delete.

        Returns:
            None

        Raises:
            ApiException: If the API request fails (for example, widget not
                found or insufficient permissions).
        """
        return self._api.delete_dashboard_widget(
            dashboard_id=dashboard_id, widget_id=widget_id
        )
