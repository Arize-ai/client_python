# UpdateModelBaselineConfigInput


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Keep comparing against the monitor&#39;s current model baseline. | 
**filters** | [**List[UpdateMonitorFilterInput]**](UpdateMonitorFilterInput.md) | Filters narrowing the comparison dataset, on fields in the monitored data. Omitting the list removes every stored filter, so send the list a &#x60;GET&#x60; returns to keep them. A list equal to the one a &#x60;GET&#x60; returns keeps every stored filter. A changed list removes each stored filter it does not send, including one a &#x60;GET&#x60; does not show. A list that adds a filter holds at most 25, and a filter it adds must not repeat an earlier entry. | [optional] 

## Example

```python
from arize._generated.api_client.models.update_model_baseline_config_input import UpdateModelBaselineConfigInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateModelBaselineConfigInput from a JSON string
update_model_baseline_config_input_instance = UpdateModelBaselineConfigInput.from_json(json)
# print the JSON string representation of the object
print(UpdateModelBaselineConfigInput.to_json())

# convert the object into a dict
update_model_baseline_config_input_dict = update_model_baseline_config_input_instance.to_dict()
# create an instance of UpdateModelBaselineConfigInput from a dict
update_model_baseline_config_input_from_dict = UpdateModelBaselineConfigInput.from_dict(update_model_baseline_config_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


