# UpdateMonitorFilterInput

A filter of `PATCH /v2/monitors/{monitor_id}`. It accepts every filter a `GET` returns. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**dimension** | [**UpdateMonitorFilterDimensionInput**](UpdateMonitorFilterDimensionInput.md) |  | 
**operator** | [**FilterOperator**](FilterOperator.md) | Comparison applied to the field. A changed filter takes the operators of &#x60;MonitorFilterInputOperator&#x60; that the field&#39;s data type supports.  | 
**values** | **List[str]** | Values compared against. A changed filter takes 1 to 100 values, each 1 to 1000 characters.  | 

## Example

```python
from arize._generated.api_client.models.update_monitor_filter_input import UpdateMonitorFilterInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateMonitorFilterInput from a JSON string
update_monitor_filter_input_instance = UpdateMonitorFilterInput.from_json(json)
# print the JSON string representation of the object
print(UpdateMonitorFilterInput.to_json())

# convert the object into a dict
update_monitor_filter_input_dict = update_monitor_filter_input_instance.to_dict()
# create an instance of UpdateMonitorFilterInput from a dict
update_monitor_filter_input_from_dict = UpdateMonitorFilterInput.from_dict(update_monitor_filter_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


