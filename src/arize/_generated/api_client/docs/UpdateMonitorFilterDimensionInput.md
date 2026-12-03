# UpdateMonitorFilterDimensionInput

The field an `UpdateMonitorFilterInput` filter applies to.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**category** | [**DimensionCategory**](DimensionCategory.md) |  | 
**name** | **str** | Exact, case-sensitive name of the field. Required on a changed filter.  | [optional] 

## Example

```python
from arize._generated.api_client.models.update_monitor_filter_dimension_input import UpdateMonitorFilterDimensionInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateMonitorFilterDimensionInput from a JSON string
update_monitor_filter_dimension_input_instance = UpdateMonitorFilterDimensionInput.from_json(json)
# print the JSON string representation of the object
print(UpdateMonitorFilterDimensionInput.to_json())

# convert the object into a dict
update_monitor_filter_dimension_input_dict = update_monitor_filter_dimension_input_instance.to_dict()
# create an instance of UpdateMonitorFilterDimensionInput from a dict
update_monitor_filter_dimension_input_from_dict = UpdateMonitorFilterDimensionInput.from_dict(update_monitor_filter_dimension_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


