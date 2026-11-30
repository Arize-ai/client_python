# UpdateLineChartWidgetRequest

Settings changed on an existing line chart widget.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**title** | **str** | Display title of the widget. | [optional] 
**grid_position** | **List[int]** | Widget position as [rowStart, colStart, rowEnd, colEnd]. The existing position is kept when omitted. | [optional] 
**creation_status** | [**WidgetCreationStatus**](WidgetCreationStatus.md) | Whether the widget is a draft or published. | [optional] 
**widget_type** | [**LineChartType**](LineChartType.md) | Visualization mode of the line chart. | [optional] 
**plots** | [**List[LineChartPlotCreateRequest]**](LineChartPlotCreateRequest.md) | Metric series displayed by the chart. | [optional] 
**time_series_metric_type** | **str** | Category of the metric displayed, for example &#x60;modelDataMetric&#x60;. | [optional] 
**monitor_id** | **str** | ID of the monitor displayed. Used by monitor-type line charts. | [optional] 
**y_min** | **float** | Lower bound of the y axis. Pass null to use automatic scaling. | [optional] 
**y_max** | **float** | Upper bound of the y axis. Pass null to use automatic scaling. | [optional] 
**y_axis_label** | **str** | Label displayed on the y axis. | [optional] 
**x_axis_label** | **str** | Label displayed on the x axis. | [optional] 
**x_axis_tilt** | **str** | Rotation applied to the x axis labels. | [optional] 
**font_size** | **str** | Font size used for chart text. | [optional] 
**show_legend** | **bool** | Whether the chart legend is displayed. | [optional] 
**legend_placement** | **str** | Position of the chart legend. | [optional] 
**timezone** | **str** | IANA timezone used to interpret the time range, for example &#x60;America/Los_Angeles&#x60;. | [optional] 
**start_time** | **datetime** | Start of a custom time range. Used with &#x60;end_time&#x60; when the widget overrides the dashboard time range. | [optional] 
**end_time** | **datetime** | End of a custom time range. Used with &#x60;start_time&#x60; when the widget overrides the dashboard time range. | [optional] 
**time_series_data_granularity** | **str** | Granularity of the time series buckets, for example &#x60;hour&#x60; or &#x60;day&#x60;. | [optional] 
**overwrite_global_time** | **bool** | Whether the widget uses its own time range instead of the dashboard time range. | [optional] 
**time_range_key** | **str** | Relative time range key, for example &#x60;7d&#x60;, or &#x60;custom&#x60; to use &#x60;start_time&#x60; and &#x60;end_time&#x60;. | [optional] 

## Example

```python
from arize._generated.api_client.models.update_line_chart_widget_request import UpdateLineChartWidgetRequest

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateLineChartWidgetRequest from a JSON string
update_line_chart_widget_request_instance = UpdateLineChartWidgetRequest.from_json(json)
# print the JSON string representation of the object
print(UpdateLineChartWidgetRequest.to_json())

# convert the object into a dict
update_line_chart_widget_request_dict = update_line_chart_widget_request_instance.to_dict()
# create an instance of UpdateLineChartWidgetRequest from a dict
update_line_chart_widget_request_from_dict = UpdateLineChartWidgetRequest.from_dict(update_line_chart_widget_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


