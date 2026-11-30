# UpdateExperimentChartWidgetRequest

Settings changed on an existing experiment chart widget.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**title** | **str** | Display title of the widget. | [optional] 
**grid_position** | **List[int]** | Widget position as [rowStart, colStart, rowEnd, colEnd]. The existing position is kept when omitted. | [optional] 
**creation_status** | [**WidgetCreationStatus**](WidgetCreationStatus.md) | Whether the widget is a draft or published. | [optional] 
**plots** | [**List[ExperimentChartPlotCreateRequest]**](ExperimentChartPlotCreateRequest.md) | Experiment metric series displayed by the chart. | [optional] 
**font_size** | **str** | Font size used for chart text. | [optional] 
**show_legend** | **bool** | Whether the chart legend is displayed. | [optional] 
**legend_placement** | **str** | Position of the chart legend. | [optional] 
**x_axis_label** | **str** | Label displayed on the x axis. | [optional] 
**x_axis_tilt** | **str** | Rotation applied to the x axis labels. | [optional] 
**y_min** | **float** | Lower bound of the y axis. Pass null to use automatic scaling. | [optional] 
**y_max** | **float** | Upper bound of the y axis. Pass null to use automatic scaling. | [optional] 

## Example

```python
from arize._generated.api_client.models.update_experiment_chart_widget_request import UpdateExperimentChartWidgetRequest

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateExperimentChartWidgetRequest from a JSON string
update_experiment_chart_widget_request_instance = UpdateExperimentChartWidgetRequest.from_json(json)
# print the JSON string representation of the object
print(UpdateExperimentChartWidgetRequest.to_json())

# convert the object into a dict
update_experiment_chart_widget_request_dict = update_experiment_chart_widget_request_instance.to_dict()
# create an instance of UpdateExperimentChartWidgetRequest from a dict
update_experiment_chart_widget_request_from_dict = UpdateExperimentChartWidgetRequest.from_dict(update_experiment_chart_widget_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


