"""Public type re-exports for the dashboards subdomain.

Widget create and update bodies are typed per widget kind. Pass the concrete
``Create*WidgetRequest`` / ``Update*WidgetRequest`` model for the widget type.

The nested request types used to build chart plots, pivot columns, and
dataset sources are exported here as well. Fields typed as a union, such as
experiment chart ``plots`` and dataset ``source_fields``, must be given a
wrapper holding one concrete variant, passed positionally. Experiment chart
``plots`` also accept plain dictionaries, which are parsed into the matching
variant; a dictionary that matches neither variant raises
``pydantic.ValidationError``.

The request models reject unknown fields at construction. Nested models passed
to a request as plain dictionaries are not checked, so build them with the
nested classes exported here.

Example:
    Build an experiment chart widget for create or update::

        from arize.dashboards.types import (
            CreateExperimentChartWidgetRequest,
            ExperimentChartPlotCreateRequest,
            ExperimentChartPlotCreateRequestOneOf,
            UpdateExperimentChartWidgetRequest,
        )

        plot = ExperimentChartPlotCreateRequest(
            ExperimentChartPlotCreateRequestOneOf(
                dataset_id="<dataset-id>",
                evaluation_metric="accuracy",
                title="Accuracy",
                position=0,
            )
        )

        widget = client.dashboards.create_widget(
            dashboard_id="<dashboard-id>",
            widget=CreateExperimentChartWidgetRequest(
                type="EXPERIMENT_CHART",
                title="Experiment accuracy",
                plots=[plot],
            ),
        )

        client.dashboards.update_widget(
            dashboard_id="<dashboard-id>",
            widget_id=widget.id,
            widget=UpdateExperimentChartWidgetRequest(plots=[plot]),
        )

    ``ExperimentChartPlotCreateRequestOneOf1`` is the variant that takes
    ``performance_metric`` in place of ``evaluation_metric``.
"""

from pydantic import ConfigDict, field_validator

from arize._generated.api_client.models.bar_chart_plot_create_request import (
    BarChartPlotCreateRequest as _GenBarChartPlotCreateRequest,
)
from arize._generated.api_client.models.bar_chart_widget import (
    BarChartWidget,
)
from arize._generated.api_client.models.create_bar_chart_widget_request import (
    CreateBarChartWidgetRequest as _GenCreateBarChartWidgetRequest,
)
from arize._generated.api_client.models.create_dashboard_widget_request import (
    CreateDashboardWidgetRequest,
)
from arize._generated.api_client.models.create_dataset_column_source_field import (
    CreateDatasetColumnSourceField as _GenCreateDatasetColumnSourceField,
)
from arize._generated.api_client.models.create_dataset_source import (
    CreateDatasetSource as _GenCreateDatasetSource,
)
from arize._generated.api_client.models.create_experiment_chart_widget_request import (
    CreateExperimentChartWidgetRequest as _GenCreateExperimentChartWidgetRequest,
)
from arize._generated.api_client.models.create_line_chart_widget_request import (
    CreateLineChartWidgetRequest as _GenCreateLineChartWidgetRequest,
)
from arize._generated.api_client.models.create_nested_json_field_source_field import (
    CreateNestedJsonFieldSourceField as _GenCreateNestedJsonFieldSourceField,
)
from arize._generated.api_client.models.create_pivot_table_widget_request import (
    CreatePivotTableWidgetRequest as _GenCreatePivotTableWidgetRequest,
)
from arize._generated.api_client.models.create_statistic_widget_request import (
    CreateStatisticWidgetRequest as _GenCreateStatisticWidgetRequest,
)
from arize._generated.api_client.models.create_text_widget_request import (
    CreateTextWidgetRequest as _GenCreateTextWidgetRequest,
)
from arize._generated.api_client.models.create_widget_filter import (
    CreateWidgetFilter as _GenCreateWidgetFilter,
)
from arize._generated.api_client.models.create_widget_source_field import (
    CreateWidgetSourceField,
)
from arize._generated.api_client.models.dashboard import (
    Dashboard,
)
from arize._generated.api_client.models.dashboard_status import (
    DashboardStatus,
)
from arize._generated.api_client.models.dashboard_summary import (
    DashboardSummary,
)
from arize._generated.api_client.models.dashboard_tag_summary import (
    DashboardTagSummary,
)
from arize._generated.api_client.models.experiment_chart_plot_create_request import (
    ExperimentChartPlotCreateRequest,
)
from arize._generated.api_client.models.experiment_chart_plot_create_request_one_of import (
    ExperimentChartPlotCreateRequestOneOf as _GenExperimentChartPlotCreateRequestOneOf,
)
from arize._generated.api_client.models.experiment_chart_plot_create_request_one_of1 import (
    ExperimentChartPlotCreateRequestOneOf1 as _GenExperimentChartPlotCreateRequestOneOf1,
)
from arize._generated.api_client.models.experiment_chart_widget import (
    ExperimentChartWidget,
)
from arize._generated.api_client.models.experiment_chart_widget_plot import (
    ExperimentChartWidgetPlot,
)
from arize._generated.api_client.models.line_chart_plot_create_request import (
    LineChartPlotCreateRequest as _GenLineChartPlotCreateRequest,
)
from arize._generated.api_client.models.line_chart_type import (
    LineChartType,
)
from arize._generated.api_client.models.line_chart_widget import (
    LineChartWidget,
)
from arize._generated.api_client.models.list_dashboard_widgets_response import (
    ListDashboardWidgetsResponse,
)
from arize._generated.api_client.models.list_dashboards_response import (
    ListDashboardsResponse,
)
from arize._generated.api_client.models.pivot_table_column_create_request import (
    PivotTableColumnCreateRequest as _GenPivotTableColumnCreateRequest,
)
from arize._generated.api_client.models.pivot_table_widget import (
    PivotTableWidget,
)
from arize._generated.api_client.models.statistic_widget import (
    StatisticWidget,
)
from arize._generated.api_client.models.text_widget import (
    TextWidget,
)
from arize._generated.api_client.models.update_bar_chart_widget_request import (
    UpdateBarChartWidgetRequest as _GenUpdateBarChartWidgetRequest,
)
from arize._generated.api_client.models.update_dashboard_widget_request import (
    UpdateDashboardWidgetRequest,
)
from arize._generated.api_client.models.update_experiment_chart_widget_request import (
    UpdateExperimentChartWidgetRequest as _GenUpdateExperimentChartWidgetRequest,
)
from arize._generated.api_client.models.update_line_chart_widget_request import (
    UpdateLineChartWidgetRequest as _GenUpdateLineChartWidgetRequest,
)
from arize._generated.api_client.models.update_pivot_table_widget_request import (
    UpdatePivotTableWidgetRequest as _GenUpdatePivotTableWidgetRequest,
)
from arize._generated.api_client.models.update_statistic_widget_request import (
    UpdateStatisticWidgetRequest as _GenUpdateStatisticWidgetRequest,
)
from arize._generated.api_client.models.update_text_widget_request import (
    UpdateTextWidgetRequest as _GenUpdateTextWidgetRequest,
)
from arize._generated.api_client.models.widget import (
    Widget,
)
from arize._generated.api_client.models.widget_creation_status import (
    WidgetCreationStatus,
)
from arize._generated.api_client.models.widget_filter import (
    WidgetFilter,
)
from arize._generated.api_client.models.widget_plot import (
    WidgetPlot,
)
from arize._generated.api_client.models.widget_source_data_type import (
    WidgetSourceDataType,
)
from arize._generated.api_client.models.widget_source_field import (
    WidgetSourceField,
)
from arize._generated.api_client.models.widget_source_field_kind import (
    WidgetSourceFieldKind,
)
from arize._generated.api_client.models.widget_summary import (
    WidgetSummary,
)
from arize._generated.api_client.models.widget_type import (
    WidgetType,
)


def _parse_experiment_plots(plots: object) -> object:
    if not isinstance(plots, list):
        return plots
    parsed = []
    for plot in plots:
        if isinstance(plot, dict):
            plot = ExperimentChartPlotCreateRequest.from_dict(plot)
        if (
            isinstance(plot, ExperimentChartPlotCreateRequest)
            and plot.actual_instance is None
        ):
            raise ValueError(
                "plot must hold ExperimentChartPlotCreateRequestOneOf or "
                "ExperimentChartPlotCreateRequestOneOf1"
            )
        parsed.append(plot)
    return parsed


class CreateWidgetFilter(_GenCreateWidgetFilter):
    """A condition that limits the data used by a widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateDatasetColumnSourceField(_GenCreateDatasetColumnSourceField):
    """A dataset column used as a chart plot source field.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateNestedJsonFieldSourceField(_GenCreateNestedJsonFieldSourceField):
    """A nested JSON field used as a chart plot source field.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateDatasetSource(_GenCreateDatasetSource):
    """Dataset, version, experiment, and fields used by a chart plot.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class BarChartPlotCreateRequest(_GenBarChartPlotCreateRequest):
    """Model or dataset metric series configuration for a bar chart.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class LineChartPlotCreateRequest(_GenLineChartPlotCreateRequest):
    """Model metric series configuration for a line chart.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class PivotTableColumnCreateRequest(_GenPivotTableColumnCreateRequest):
    """A dimension or metric column displayed by a pivot table.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class ExperimentChartPlotCreateRequestOneOf(
    _GenExperimentChartPlotCreateRequestOneOf
):
    """Experiment chart series identified by ``evaluation_metric``.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class ExperimentChartPlotCreateRequestOneOf1(
    _GenExperimentChartPlotCreateRequestOneOf1
):
    """Experiment chart series identified by ``performance_metric``.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateBarChartWidgetRequest(_GenCreateBarChartWidgetRequest):
    """Settings for a new bar chart widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateExperimentChartWidgetRequest(
    _GenCreateExperimentChartWidgetRequest
):
    """Settings for a new experiment chart widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")

    @field_validator("plots", mode="before")
    @classmethod
    def _parse_plots(cls, plots: object) -> object:
        return _parse_experiment_plots(plots)


class CreateLineChartWidgetRequest(_GenCreateLineChartWidgetRequest):
    """Settings for a new line chart widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreatePivotTableWidgetRequest(_GenCreatePivotTableWidgetRequest):
    """Settings for a new pivot table widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateStatisticWidgetRequest(_GenCreateStatisticWidgetRequest):
    """Settings for a new statistic widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class CreateTextWidgetRequest(_GenCreateTextWidgetRequest):
    """Settings for a new text widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class UpdateBarChartWidgetRequest(_GenUpdateBarChartWidgetRequest):
    """Settings to change on a bar chart widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class UpdateExperimentChartWidgetRequest(
    _GenUpdateExperimentChartWidgetRequest
):
    """Settings to change on an experiment chart widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")

    @field_validator("plots", mode="before")
    @classmethod
    def _parse_plots(cls, plots: object) -> object:
        return _parse_experiment_plots(plots)


class UpdateLineChartWidgetRequest(_GenUpdateLineChartWidgetRequest):
    """Settings to change on a line chart widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class UpdatePivotTableWidgetRequest(_GenUpdatePivotTableWidgetRequest):
    """Settings to change on a pivot table widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class UpdateStatisticWidgetRequest(_GenUpdateStatisticWidgetRequest):
    """Settings to change on a statistic widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


class UpdateTextWidgetRequest(_GenUpdateTextWidgetRequest):
    """Settings to change on a text widget.

    Raises ``pydantic.ValidationError`` if given an unknown field.
    """

    model_config = ConfigDict(extra="forbid")


CreateWidgetRequest = (
    CreateBarChartWidgetRequest
    | CreateExperimentChartWidgetRequest
    | CreateLineChartWidgetRequest
    | CreatePivotTableWidgetRequest
    | CreateStatisticWidgetRequest
    | CreateTextWidgetRequest
)

UpdateWidgetRequest = (
    UpdateBarChartWidgetRequest
    | UpdateExperimentChartWidgetRequest
    | UpdateLineChartWidgetRequest
    | UpdatePivotTableWidgetRequest
    | UpdateStatisticWidgetRequest
    | UpdateTextWidgetRequest
)

DashboardWidget = (
    BarChartWidget
    | ExperimentChartWidget
    | LineChartWidget
    | PivotTableWidget
    | StatisticWidget
    | TextWidget
)

__all__ = [
    "BarChartPlotCreateRequest",
    "BarChartWidget",
    "CreateBarChartWidgetRequest",
    "CreateDashboardWidgetRequest",
    "CreateDatasetColumnSourceField",
    "CreateDatasetSource",
    "CreateExperimentChartWidgetRequest",
    "CreateLineChartWidgetRequest",
    "CreateNestedJsonFieldSourceField",
    "CreatePivotTableWidgetRequest",
    "CreateStatisticWidgetRequest",
    "CreateTextWidgetRequest",
    "CreateWidgetFilter",
    "CreateWidgetRequest",
    "CreateWidgetSourceField",
    "Dashboard",
    "DashboardStatus",
    "DashboardSummary",
    "DashboardTagSummary",
    "DashboardWidget",
    "ExperimentChartPlotCreateRequest",
    "ExperimentChartPlotCreateRequestOneOf",
    "ExperimentChartPlotCreateRequestOneOf1",
    "ExperimentChartWidget",
    "ExperimentChartWidgetPlot",
    "LineChartPlotCreateRequest",
    "LineChartType",
    "LineChartWidget",
    "ListDashboardWidgetsResponse",
    "ListDashboardsResponse",
    "PivotTableColumnCreateRequest",
    "PivotTableWidget",
    "StatisticWidget",
    "TextWidget",
    "UpdateBarChartWidgetRequest",
    "UpdateDashboardWidgetRequest",
    "UpdateExperimentChartWidgetRequest",
    "UpdateLineChartWidgetRequest",
    "UpdatePivotTableWidgetRequest",
    "UpdateStatisticWidgetRequest",
    "UpdateTextWidgetRequest",
    "UpdateWidgetRequest",
    "Widget",
    "WidgetCreationStatus",
    "WidgetFilter",
    "WidgetPlot",
    "WidgetSourceDataType",
    "WidgetSourceField",
    "WidgetSourceFieldKind",
    "WidgetSummary",
    "WidgetType",
]
