# CreateDriftMonitorRequest


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Creates a drift monitor over an ML project&#39;s production data. | 
**project_id** | **str** | The ML project to monitor (base64 global ID). | 
**name** | **str** | Human-readable name of the monitor. 1 to 255 characters after surrounding whitespace is trimmed.  | 
**metric** | [**DriftMetric**](DriftMetric.md) | The drift metric computed over &#x60;dimension&#x60;. Numeric dimensions support &#x60;PSI&#x60;, &#x60;KL&#x60;, &#x60;JS&#x60; and &#x60;KS&#x60;. Categorical dimensions support &#x60;PSI&#x60;, &#x60;KL&#x60; and &#x60;JS&#x60;. Embedding features support &#x60;EUCLIDEAN_DISTANCE&#x60; and &#x60;COSINE_SIMILARITY&#x60;. String-list dimensions cannot be monitored. Whether a dimension is numeric or categorical follows how Arize graphs it, not only its data type: on a classification project, a numeric prediction, actual or class label is categorical, so &#x60;KS&#x60; is not supported for it.  | 
**dimension** | [**MlDimensionInput**](MlDimensionInput.md) | The field whose distribution is compared, in production data. | 
**baseline_config** | [**BaselineConfigInput**](BaselineConfigInput.md) |  | 
**environment** | **str** | The environment the monitor reads. Drift monitors read production data only.  | [optional] 
**model_versions** | **List[str]** | External model version IDs the data is limited to, at most 100 with no duplicates, each an existing version of the project. Defaults to all versions.  | [optional] 
**threshold** | [**ThresholdConfigInput**](ThresholdConfigInput.md) |  | 
**evaluation_window_length_seconds** | **int** | Length of the evaluated window, in seconds: a whole number of hours up to 8760 hours.  | [optional] [default to 259200]
**delay_seconds** | **int** | Delay before a window is evaluated, in seconds, so late-arriving data is counted. 0 to 15552000.  | [optional] [default to 0]
**filters** | [**List[MlFilterInput]**](MlFilterInput.md) | Filters narrowing the production data the metric is computed over. At most 25. Defaults to no filters.  | [optional] 
**notification_configs** | [**List[NotificationConfigInput]**](NotificationConfigInput.md) | Destinations notified on a triggered transition. At most 50, with no duplicate destination. Defaults to none.  | [optional] 
**notifications_enabled** | **bool** | Whether notifications fire on a triggered transition. | [optional] [default to True]
**manual_evaluation_enabled** | **bool** | Evaluate the monitor only on demand. Cannot be combined with an enabled &#x60;scheduled_runtime&#x60; or with &#x60;downtime&#x60;.  | [optional] [default to False]
**downtime** | [**DowntimeConfigInput**](DowntimeConfigInput.md) | A recurring pause during which the monitor does not trigger. Defaults to none. | [optional] 
**scheduled_runtime** | [**ScheduledRuntimeConfigInput**](ScheduledRuntimeConfigInput.md) | When the monitor evaluates. Defaults to a disabled schedule, so the monitor evaluates continuously.  | [optional] 
**notes** | **str** | Notes included in notifications, at most 1000 characters. Supports the monitor notes variables; &#x60;{{threshold2.*}}&#x60; variables require a range threshold.  | [optional] 

## Example

```python
from arize._generated.api_client.models.create_drift_monitor_request import CreateDriftMonitorRequest

# TODO update the JSON string below
json = "{}"
# create an instance of CreateDriftMonitorRequest from a JSON string
create_drift_monitor_request_instance = CreateDriftMonitorRequest.from_json(json)
# print the JSON string representation of the object
print(CreateDriftMonitorRequest.to_json())

# convert the object into a dict
create_drift_monitor_request_dict = create_drift_monitor_request_instance.to_dict()
# create an instance of CreateDriftMonitorRequest from a dict
create_drift_monitor_request_from_dict = CreateDriftMonitorRequest.from_dict(create_drift_monitor_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


