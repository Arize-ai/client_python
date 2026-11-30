"""Tests for arize.dashboards.types public re-exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import BaseModel, ValidationError

import arize.dashboards.types as types_module
from arize._generated import api_client as gen
from arize.dashboards.types import (
    BarChartPlotCreateRequest,
    CreateBarChartWidgetRequest,
    CreateDashboardWidgetRequest,
    CreateDatasetColumnSourceField,
    CreateDatasetSource,
    CreateExperimentChartWidgetRequest,
    CreateLineChartWidgetRequest,
    CreateNestedJsonFieldSourceField,
    CreatePivotTableWidgetRequest,
    CreateStatisticWidgetRequest,
    CreateTextWidgetRequest,
    CreateWidgetFilter,
    CreateWidgetSourceField,
    Dashboard,
    ExperimentChartPlotCreateRequest,
    ExperimentChartPlotCreateRequestOneOf,
    ExperimentChartPlotCreateRequestOneOf1,
    LineChartPlotCreateRequest,
    ListDashboardsResponse,
    PivotTableColumnCreateRequest,
    UpdateBarChartWidgetRequest,
    UpdateDashboardWidgetRequest,
    UpdateExperimentChartWidgetRequest,
    UpdateLineChartWidgetRequest,
    UpdatePivotTableWidgetRequest,
    UpdateStatisticWidgetRequest,
    UpdateTextWidgetRequest,
    WidgetSourceDataType,
)

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.unit
class TestDashboardsTypes:
    """Tests for the dashboards types module re-exports."""

    def test_all_exports_are_accessible(self) -> None:
        """Every name in __all__ should be accessible as a module attribute."""
        for name in types_module.__all__:
            assert hasattr(types_module, name), f"{name} missing from module"
            assert getattr(types_module, name) is not None, f"{name} is None"

    def test_expected_names_in_all(self) -> None:
        """__all__ should contain the expected public type names."""
        assert "Dashboard" in types_module.__all__
        assert "ListDashboardsResponse" in types_module.__all__
        assert "CreateWidgetRequest" in types_module.__all__
        assert "UpdateWidgetRequest" in types_module.__all__
        assert "DashboardWidget" in types_module.__all__

    def test_nested_request_types_are_exported(self) -> None:
        """Nested request types should be importable without private paths."""
        for name in (
            "BarChartPlotCreateRequest",
            "LineChartPlotCreateRequest",
            "LineChartType",
            "PivotTableColumnCreateRequest",
            "CreateDatasetSource",
            "CreateDatasetColumnSourceField",
            "CreateNestedJsonFieldSourceField",
            "ExperimentChartPlotCreateRequest",
            "ExperimentChartPlotCreateRequestOneOf",
            "ExperimentChartPlotCreateRequestOneOf1",
        ):
            assert name in types_module.__all__, f"{name} not in __all__"

    def test_experiment_chart_create_serializes_plot(self) -> None:
        """The documented create example should serialize the plot."""
        plot = ExperimentChartPlotCreateRequest(
            ExperimentChartPlotCreateRequestOneOf(
                dataset_id="ds-1",
                evaluation_metric="accuracy",
                title="Accuracy",
                position=0,
            )
        )
        request = CreateExperimentChartWidgetRequest(
            type="EXPERIMENT_CHART", title="Experiment accuracy", plots=[plot]
        )

        assert request.to_dict()["plots"] == [
            {
                "dataset_id": "ds-1",
                "evaluation_metric": "accuracy",
                "title": "Accuracy",
                "position": 0,
            }
        ]

    def test_experiment_chart_update_serializes_plot(self) -> None:
        """The documented update example should serialize the plot."""
        plot = ExperimentChartPlotCreateRequest(
            ExperimentChartPlotCreateRequestOneOf1(
                dataset_id="ds-1",
                performance_metric="accuracy",
                title="Accuracy",
            )
        )
        request = UpdateExperimentChartWidgetRequest(plots=[plot])

        assert request.to_dict()["plots"] == [
            {
                "dataset_id": "ds-1",
                "performance_metric": "accuracy",
                "title": "Accuracy",
            }
        ]

    def test_bar_chart_dataset_source_serializes_source_fields(self) -> None:
        """Dataset sources should be buildable from exported types."""
        source = CreateDatasetSource(
            dataset_id="ds-1",
            source_fields=[
                CreateWidgetSourceField(
                    CreateDatasetColumnSourceField(
                        kind="DATASET_COLUMN",
                        data_type=WidgetSourceDataType.STRING,
                        column_name="output",
                    )
                )
            ],
        )
        plot = BarChartPlotCreateRequest(
            title="Output",
            dimension_category="prediction",
            dataset_source=source,
        )

        assert plot.to_dict()["dataset_source"]["source_fields"] == [
            {
                "kind": "DATASET_COLUMN",
                "data_type": "STRING",
                "column_name": "output",
            }
        ]

    def test_pivot_table_column_is_constructible(self) -> None:
        """Pivot columns should be buildable from the exported type."""
        column = PivotTableColumnCreateRequest(
            dimension="prediction", aggregation="count"
        )

        assert column.to_dict() == {
            "dimension": "prediction",
            "aggregation": "count",
        }

    def test_update_text_widget_rejects_unknown_field(self) -> None:
        """A misspelled field should fail instead of being dropped."""
        with pytest.raises(ValidationError, match="tytle"):
            UpdateTextWidgetRequest(tytle="New title")  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "request_cls",
        [
            UpdateBarChartWidgetRequest,
            UpdateExperimentChartWidgetRequest,
            UpdateLineChartWidgetRequest,
            UpdatePivotTableWidgetRequest,
            UpdateStatisticWidgetRequest,
            UpdateTextWidgetRequest,
        ],
    )
    def test_update_widget_requests_reject_unknown_fields(
        self, request_cls: type[BaseModel]
    ) -> None:
        """Every widget family should reject unknown fields."""
        with pytest.raises(ValidationError, match="not_a_field"):
            request_cls(not_a_field="x")

    def test_create_text_widget_rejects_unknown_field(self) -> None:
        """A misspelled create field should fail instead of being dropped."""
        with pytest.raises(ValidationError, match="tytle"):
            CreateTextWidgetRequest(  # type: ignore[call-arg]
                type="TEXT", title="t", content="c", tytle="x"
            )

    @pytest.mark.parametrize(
        "request_cls",
        [
            CreateBarChartWidgetRequest,
            CreateExperimentChartWidgetRequest,
            CreateLineChartWidgetRequest,
            CreatePivotTableWidgetRequest,
            CreateStatisticWidgetRequest,
            CreateTextWidgetRequest,
            BarChartPlotCreateRequest,
            LineChartPlotCreateRequest,
            PivotTableColumnCreateRequest,
            CreateWidgetFilter,
            CreateDatasetSource,
            CreateDatasetColumnSourceField,
            CreateNestedJsonFieldSourceField,
            ExperimentChartPlotCreateRequestOneOf,
            ExperimentChartPlotCreateRequestOneOf1,
        ],
    )
    def test_create_and_nested_requests_reject_unknown_fields(
        self, request_cls: type[BaseModel]
    ) -> None:
        """Create and nested request models should reject unknown fields."""
        with pytest.raises(ValidationError, match="not_a_field"):
            request_cls(not_a_field="x")

    def test_line_chart_plot_rejects_misspelled_field(self) -> None:
        """A misspelled nested plot field should fail at construction."""
        with pytest.raises(ValidationError, match="tytle"):
            LineChartPlotCreateRequest(  # type: ignore[call-arg]
                model_id="m", title="t", metric="x", tytle="y"
            )

    @pytest.mark.parametrize(
        ("request_factory", "widget_type"),
        [
            (
                lambda: CreateBarChartWidgetRequest(
                    type="BAR_CHART",
                    title="t",
                    plots=[
                        BarChartPlotCreateRequest(
                            title="p", dimension_category="prediction"
                        )
                    ],
                ),
                "BAR_CHART",
            ),
            (
                lambda: CreateExperimentChartWidgetRequest(
                    type="EXPERIMENT_CHART",
                    title="t",
                    plots=[
                        ExperimentChartPlotCreateRequest(
                            ExperimentChartPlotCreateRequestOneOf(
                                dataset_id="d",
                                evaluation_metric="accuracy",
                                title="p",
                            )
                        )
                    ],
                ),
                "EXPERIMENT_CHART",
            ),
            (
                lambda: CreateLineChartWidgetRequest(
                    type="LINE_CHART",
                    title="t",
                    time_series_metric_type="MODEL",
                ),
                "LINE_CHART",
            ),
            (
                lambda: CreatePivotTableWidgetRequest(
                    type="PIVOT_TABLE",
                    title="t",
                    columns=[
                        PivotTableColumnCreateRequest(
                            dimension="d", aggregation="count"
                        )
                    ],
                    filters=[],
                ),
                "PIVOT_TABLE",
            ),
            (
                lambda: CreateStatisticWidgetRequest(
                    type="STATISTIC",
                    title="t",
                    aggregation="count",
                    time_series_metric_type="MODEL",
                    filters=[],
                ),
                "STATISTIC",
            ),
            (
                lambda: CreateTextWidgetRequest(
                    type="TEXT", title="t", content="c"
                ),
                "TEXT",
            ),
        ],
    )
    def test_create_requests_work_with_generated_union_wrapper(
        self, request_factory: Callable[[], BaseModel], widget_type: str
    ) -> None:
        """Strict create models should be accepted by the union wrapper."""
        request = request_factory()

        body = CreateDashboardWidgetRequest(request)

        assert body.actual_instance is request
        serialized = body.to_dict()
        assert serialized is not None
        assert serialized["type"] == widget_type

    @pytest.mark.parametrize(
        "request_cls",
        [
            UpdateBarChartWidgetRequest,
            UpdateExperimentChartWidgetRequest,
            UpdateLineChartWidgetRequest,
            UpdatePivotTableWidgetRequest,
            UpdateStatisticWidgetRequest,
            UpdateTextWidgetRequest,
        ],
    )
    def test_update_requests_work_with_generated_union_wrapper(
        self, request_cls: type[BaseModel]
    ) -> None:
        """Strict update models should be accepted by the union wrapper."""
        request = request_cls(title="New title")

        body = UpdateDashboardWidgetRequest(request)

        assert body.actual_instance is request
        assert body.to_dict() == {"title": "New title"}

    def test_plain_dict_plot_is_parsed_into_variant(self) -> None:
        """Plain dict plots should be parsed into the concrete variant."""
        request = CreateExperimentChartWidgetRequest(
            type="EXPERIMENT_CHART",
            title="t",
            plots=[
                {  # type: ignore[list-item]
                    "dataset_id": "d",
                    "evaluation_metric": "accuracy",
                    "title": "p",
                }
            ],
        )

        assert isinstance(
            request.plots[0].actual_instance,
            gen.ExperimentChartPlotCreateRequestOneOf,
        )
        assert request.to_dict()["plots"] == [
            {
                "dataset_id": "d",
                "evaluation_metric": "accuracy",
                "title": "p",
            }
        ]

    def test_update_plain_dict_plot_is_parsed_into_variant(self) -> None:
        """Update requests should parse dict plots as well."""
        request = UpdateExperimentChartWidgetRequest(
            plots=[  # type: ignore[list-item]
                {
                    "dataset_id": "d",
                    "performance_metric": "accuracy",
                    "title": "p",
                }
            ]
        )

        assert isinstance(
            request.plots[0].actual_instance,
            gen.ExperimentChartPlotCreateRequestOneOf1,
        )

    def test_invalid_dict_plot_raises_validation_error(self) -> None:
        """A dict matching no plot variant should fail at construction."""
        with pytest.raises(ValidationError, match="No match found"):
            CreateExperimentChartWidgetRequest(
                type="EXPERIMENT_CHART",
                title="t",
                plots=[{"dataset_id": "d", "title": "p"}],  # type: ignore[list-item]
            )

    def test_empty_plot_wrapper_raises_validation_error(self) -> None:
        """A wrapper built from keyword arguments holds no plot."""
        with pytest.raises(ValidationError, match="plot must hold"):
            UpdateExperimentChartWidgetRequest(
                plots=[
                    ExperimentChartPlotCreateRequest(
                        dataset_id="d",  # type: ignore[call-arg]
                        evaluation_metric="accuracy",
                    )
                ]
            )

    def test_types_extend_generated_models(self) -> None:
        """SDK request models should subclass the generated models."""
        assert issubclass(CreateTextWidgetRequest, gen.CreateTextWidgetRequest)
        assert issubclass(UpdateTextWidgetRequest, gen.UpdateTextWidgetRequest)
        assert Dashboard is gen.Dashboard
        assert ListDashboardsResponse is gen.ListDashboardsResponse
