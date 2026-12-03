# UpdateCustomBaselineWindowInput

The custom comparison window sent to `PATCH /v2/monitors/{monitor_id}`. It accepts every window a `GET` returns. A window equal to the one a `GET` returns is kept as stored, and any other window follows the bounds on its fields. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Compare against data between two timestamps. | 
**fixed_start_date** | **datetime** | Start of the comparison range, with a UTC offset. A changed window starts before &#x60;fixed_end_date&#x60;.  | 
**fixed_end_date** | **datetime** | End of the comparison range, with a UTC offset. | 
**moving_window_seconds** | **int** | Length of the moving window, in seconds. A changed window takes a whole number of hours from 1 to 19710.  | 
**moving_window_delay_seconds** | **int** | How far before the evaluation time the moving window ends, in seconds. A changed window takes a whole number of hours from 0 to 19710.  | 

## Example

```python
from arize._generated.api_client.models.update_custom_baseline_window_input import UpdateCustomBaselineWindowInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateCustomBaselineWindowInput from a JSON string
update_custom_baseline_window_input_instance = UpdateCustomBaselineWindowInput.from_json(json)
# print the JSON string representation of the object
print(UpdateCustomBaselineWindowInput.to_json())

# convert the object into a dict
update_custom_baseline_window_input_dict = update_custom_baseline_window_input_instance.to_dict()
# create an instance of UpdateCustomBaselineWindowInput from a dict
update_custom_baseline_window_input_from_dict = UpdateCustomBaselineWindowInput.from_dict(update_custom_baseline_window_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


