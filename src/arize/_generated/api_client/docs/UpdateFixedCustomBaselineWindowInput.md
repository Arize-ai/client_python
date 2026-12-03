# UpdateFixedCustomBaselineWindowInput


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Compare against data between two timestamps. | 
**fixed_start_date** | **datetime** | Start of the comparison range, with a UTC offset. A changed window starts before &#x60;fixed_end_date&#x60;.  | 
**fixed_end_date** | **datetime** | End of the comparison range, with a UTC offset. | 

## Example

```python
from arize._generated.api_client.models.update_fixed_custom_baseline_window_input import UpdateFixedCustomBaselineWindowInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateFixedCustomBaselineWindowInput from a JSON string
update_fixed_custom_baseline_window_input_instance = UpdateFixedCustomBaselineWindowInput.from_json(json)
# print the JSON string representation of the object
print(UpdateFixedCustomBaselineWindowInput.to_json())

# convert the object into a dict
update_fixed_custom_baseline_window_input_dict = update_fixed_custom_baseline_window_input_instance.to_dict()
# create an instance of UpdateFixedCustomBaselineWindowInput from a dict
update_fixed_custom_baseline_window_input_from_dict = UpdateFixedCustomBaselineWindowInput.from_dict(update_fixed_custom_baseline_window_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


