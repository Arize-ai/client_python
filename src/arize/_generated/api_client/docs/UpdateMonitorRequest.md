# UpdateMonitorRequest

The fields of a monitor to change. An omitted field keeps its stored value, and a field sent with the value the monitor already has is not a change. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**name** | **str** | Human-readable name of the monitor. 1 to 255 characters after surrounding whitespace is trimmed.  | [optional] 
**threshold** | [**ThresholdConfigInput**](ThresholdConfigInput.md) |  | [optional] 
**evaluation_window_length_seconds** | **int** | Length of the evaluated window, in seconds: 300, 600, 900, 1800, or a whole number of hours up to 8760 hours. &#x60;DRIFT&#x60; monitors take a whole number of hours only.  | [optional] 
**delay_seconds** | **int** | Delay before a window is evaluated, in seconds, so late-arriving data is counted. 0 to 15552000.  | [optional] 
**filters** | [**List[UpdateMonitorFilterInput]**](UpdateMonitorFilterInput.md) | Filters narrowing the data the metric is computed over. A list equal to the one a &#x60;GET&#x60; returns is not a change and keeps every stored filter. A changed list replaces the stored filters. It keeps each filter sent as a &#x60;GET&#x60; shows it as stored and removes each stored filter it does not send, including one a &#x60;GET&#x60; does not show. A list that removes a filter storing the monitor&#39;s versions, which a &#x60;GET&#x60; shows in both &#x60;filters&#x60; and &#x60;model_versions&#x60;, returns &#x60;422&#x60;. Every other filter the list sends follows the filter rules of &#x60;POST /v2/monitors&#x60; for the monitor&#39;s type: &#x60;TRACING&#x60; monitors filter on &#x60;SPAN_ATTRIBUTE&#x60; and &#x60;LLM_EVAL&#x60; attributes in the project&#39;s recent tracing data, and other monitors filter on the &#x60;MlDimensionCategory&#x60; fields of the environment the monitor evaluates. A list that adds a filter holds at most 25, and a filter it adds must not repeat an earlier entry.  | [optional] 
**notification_configs** | [**List[NotificationConfigInput]**](NotificationConfigInput.md) | Destinations notified on a triggered transition. Replaces every stored destination, and &#x60;[]&#x60; removes them all. At most 50, with no duplicate destination. A &#x60;WEBHOOK&#x60; entry takes only &#x60;type&#x60; and &#x60;id&#x60;, so remove &#x60;url&#x60; from entries copied from a monitor.  | [optional] 
**notifications_enabled** | **bool** | Whether notifications fire on a triggered transition. | [optional] 
**manual_evaluation_enabled** | **bool** | Evaluate the monitor only on demand. Cannot be combined with an enabled &#x60;scheduled_runtime&#x60; or with &#x60;downtime&#x60;, whether stored or sent in the same request.  | [optional] 
**downtime** | [**DowntimeConfigInput**](DowntimeConfigInput.md) | A recurring pause during which the monitor does not trigger. Replaces the stored downtime, and &#x60;null&#x60; removes it.  | [optional] 
**scheduled_runtime** | [**ScheduledRuntimeConfigInput**](ScheduledRuntimeConfigInput.md) | When the monitor evaluates. Replaces the stored schedule, and &#x60;null&#x60; resets it to a disabled schedule, so the monitor evaluates continuously.  | [optional] 
**notes** | **str** | Notes included in notifications, at most 1000 characters. Supports the monitor notes variables; &#x60;{{threshold2.*}}&#x60; variables require a range threshold. &#x60;null&#x60; or &#x60;\&quot;\&quot;&#x60; removes the notes.  | [optional] 
**model_versions** | **List[str]** | External model version IDs the data is limited to. Replaces the stored versions, and &#x60;[]&#x60; evaluates every version. A version a &#x60;GET&#x60; shows is kept as stored. Every other version must be an existing version of the project that the list does not repeat, and a list that adds one holds at most 100. A changed list returns &#x60;422&#x60; for a monitor that stores its versions on its filters, which a &#x60;GET&#x60; shows in both &#x60;filters&#x60; and &#x60;model_versions&#x60;. Not accepted on &#x60;TRACING&#x60; monitors.  | [optional] 
**baseline_config** | [**UpdateBaselineConfigInput**](UpdateBaselineConfigInput.md) |  | [optional] 

## Example

```python
from arize._generated.api_client.models.update_monitor_request import UpdateMonitorRequest

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateMonitorRequest from a JSON string
update_monitor_request_instance = UpdateMonitorRequest.from_json(json)
# print the JSON string representation of the object
print(UpdateMonitorRequest.to_json())

# convert the object into a dict
update_monitor_request_dict = update_monitor_request_instance.to_dict()
# create an instance of UpdateMonitorRequest from a dict
update_monitor_request_from_dict = UpdateMonitorRequest.from_dict(update_monitor_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


