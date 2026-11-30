# CustomMetricMonitor


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**id** | **str** | Unique identifier for the monitor (base64 global ID). | 
**name** | **str** | Human-readable name of the monitor. | 
**type** | **str** | Identifies this monitor as a custom metric monitor. | 
**project_id** | **str** | The project that the monitor belongs to (base64 global ID).  | 
**uri** | **str** | The UI deep link to the monitor. | [readonly] 
**status** | [**MonitorStatus**](MonitorStatus.md) | Current evaluation state. Read-only. | 
**threshold** | [**ThresholdConfig**](ThresholdConfig.md) |  | 
**notifications_enabled** | **bool** | Whether notifications fire on a triggered transition. | [default to True]
**manual_evaluation_enabled** | **bool** | Whether the monitor is evaluated manually rather than on the automatic cadence. | [default to False]
**created_by_user_id** | **str** | The user who created the monitor (base64 global ID). | 
**filters** | [**List[MonitorFilter]**](MonitorFilter.md) | Data filters applied to the monitor&#39;s metric. Omitted when the metric is computed over all data.  | [optional] 
**notification_configs** | [**List[NotificationConfig]**](NotificationConfig.md) | Notification channels (email / integration / webhook) notified on a triggered transition. Omitted when no channels are configured.  | [optional] 
**created_at** | **datetime** | When the monitor was created. | [readonly] 
**updated_at** | **datetime** | When the monitor was last updated. | [readonly] 
**downtime** | [**DowntimeConfig**](DowntimeConfig.md) |  | [optional] 
**scheduled_runtime** | [**ScheduledRuntimeConfig**](ScheduledRuntimeConfig.md) |  | [optional] 
**evaluation_window_length_seconds** | **int** | The length of the evaluation window in seconds. Omitted when unset.  | [optional] 
**delay_seconds** | **int** | The delay applied before evaluating a window, in seconds. Omitted when unset.  | [optional] 
**evaluated_at** | **datetime** | The last time the metric was computed. Omitted if it has never been evaluated. | [optional] [readonly] 
**latest_computed_value** | **float** | The most recently computed metric value. Omitted if it has never been evaluated. | [optional] [readonly] 
**notes** | **str** | Free-form notes attached to the monitor. Omitted when unset. | [optional] 
**custom_metric_id** | **str** | The custom metric this monitor evaluates (base64 global ID).   | 
**environment** | [**MlMonitorEnvironment**](MlMonitorEnvironment.md) |  | [optional] 
**model_versions** | **List[str]** | The model versions the metric is scoped to. An empty array means all model versions.  | 
**positive_class_value** | **str** | The positive class the custom metric is computed for. Omitted when unset. | [optional] 

## Example

```python
from arize._generated.api_client.models.custom_metric_monitor import CustomMetricMonitor

# TODO update the JSON string below
json = "{}"
# create an instance of CustomMetricMonitor from a JSON string
custom_metric_monitor_instance = CustomMetricMonitor.from_json(json)
# print the JSON string representation of the object
print(CustomMetricMonitor.to_json())

# convert the object into a dict
custom_metric_monitor_dict = custom_metric_monitor_instance.to_dict()
# create an instance of CustomMetricMonitor from a dict
custom_metric_monitor_from_dict = CustomMetricMonitor.from_dict(custom_metric_monitor_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


