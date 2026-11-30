# CreatePerformanceMonitorRequest


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Creates a performance monitor over an ML project&#39;s predictions and actuals. | 
**project_id** | **str** | The ML project to monitor (base64 global ID). | 
**name** | **str** | Human-readable name of the monitor. 1 to 255 characters after surrounding whitespace is trimmed.  | 
**metric** | [**PerformanceMetricInput**](PerformanceMetricInput.md) | The performance metric to evaluate. It must be one the project&#39;s model and data support; a &#x60;422&#x60; for an unsupported metric lists the metrics the project supports.  | 
**environment** | [**MlMonitorEnvironment**](MlMonitorEnvironment.md) | The environment whose data is monitored. | [optional] 
**model_versions** | **List[str]** | External model version IDs the data is limited to, at most 100 with no duplicates, each an existing version of the project. Defaults to all versions.  | [optional] 
**positive_class_value** | **str** | The class the metric treats as positive, matched exactly against the prediction labels. On &#x60;multi_class&#x60; projects it is the prediction class a per-class metric such as &#x60;MULTI_CLASS_PRECISION&#x60; is computed for. Defaults to the project&#39;s configured positive class, so it is required only when the metric needs a positive class and the project has none configured. A metric that does not use a positive class accepts only the project&#39;s configured class.  | [optional] 
**metric_at_ranking_k_value** | **int** | The rank cutoff &#x60;k&#x60; for ranking metrics computed at &#x60;k&#x60;, such as &#x60;NDCG&#x60;. Required for those metrics and rejected for every other metric. The project&#39;s default cutoff is not applied.  | [optional] 
**threshold** | [**ThresholdConfigInput**](ThresholdConfigInput.md) |  | 
**evaluation_window_length_seconds** | **int** | Length of the evaluated window, in seconds: 300, 600, 900, 1800, or a whole number of hours up to 8760 hours.  | [optional] [default to 259200]
**delay_seconds** | **int** | Delay before a window is evaluated, in seconds, so late-arriving data is counted. 0 to 15552000.  | [optional] [default to 0]
**filters** | [**List[MlFilterInput]**](MlFilterInput.md) | Filters narrowing the data the metric is computed over. At most 25. Defaults to no filters.  | [optional] 
**notification_configs** | [**List[NotificationConfigInput]**](NotificationConfigInput.md) | Destinations notified on a triggered transition. At most 50, with no duplicate destination. Defaults to none.  | [optional] 
**notifications_enabled** | **bool** | Whether notifications fire on a triggered transition. | [optional] [default to True]
**manual_evaluation_enabled** | **bool** | Evaluate the monitor only on demand. Cannot be combined with an enabled &#x60;scheduled_runtime&#x60; or with &#x60;downtime&#x60;.  | [optional] [default to False]
**downtime** | [**DowntimeConfigInput**](DowntimeConfigInput.md) | A recurring pause during which the monitor does not trigger. Defaults to none. | [optional] 
**scheduled_runtime** | [**ScheduledRuntimeConfigInput**](ScheduledRuntimeConfigInput.md) | When the monitor evaluates. Defaults to a disabled schedule, so the monitor evaluates continuously.  | [optional] 
**notes** | **str** | Notes included in notifications, at most 1000 characters. Supports the monitor notes variables; &#x60;{{threshold2.*}}&#x60; variables require a range threshold.  | [optional] 

## Example

```python
from arize._generated.api_client.models.create_performance_monitor_request import CreatePerformanceMonitorRequest

# TODO update the JSON string below
json = "{}"
# create an instance of CreatePerformanceMonitorRequest from a JSON string
create_performance_monitor_request_instance = CreatePerformanceMonitorRequest.from_json(json)
# print the JSON string representation of the object
print(CreatePerformanceMonitorRequest.to_json())

# convert the object into a dict
create_performance_monitor_request_dict = create_performance_monitor_request_instance.to_dict()
# create an instance of CreatePerformanceMonitorRequest from a dict
create_performance_monitor_request_from_dict = CreatePerformanceMonitorRequest.from_dict(create_performance_monitor_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


