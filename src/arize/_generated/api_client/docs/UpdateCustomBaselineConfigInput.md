# UpdateCustomBaselineConfigInput


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Compare against a fixed or moving window of production data. | 
**window** | [**UpdateCustomBaselineWindowInput**](UpdateCustomBaselineWindowInput.md) |  | 
**model_versions** | **List[str]** | External model version IDs the comparison dataset is limited to. Omitting the list removes every stored version, so the comparison dataset covers every version. Send the list a &#x60;GET&#x60; returns to keep them. A list equal to the one a &#x60;GET&#x60; returns keeps the stored versions. A changed list replaces them and keeps each version a &#x60;GET&#x60; shows as stored. Every other version must be an existing version of the project that the list does not repeat, and a list that adds one holds at most 100. A changed list returns &#x60;422&#x60; for a monitor whose comparison dataset stores its versions on its filters, which a &#x60;GET&#x60; shows in both &#x60;baseline_config.filters&#x60; and &#x60;baseline_config.model_versions&#x60;. On such a monitor, a request that omits the list returns &#x60;422&#x60; too.  | [optional] 
**filters** | [**List[UpdateMonitorFilterInput]**](UpdateMonitorFilterInput.md) | Filters narrowing the comparison dataset, on fields in the project&#39;s production data. Omitting the list removes every stored filter, so send the list a &#x60;GET&#x60; returns to keep them. A list equal to the one a &#x60;GET&#x60; returns keeps every stored filter. A changed list removes each stored filter it does not send, including one a &#x60;GET&#x60; does not show. A list that adds a filter holds at most 25, and a filter it adds must not repeat an earlier entry. | [optional] 

## Example

```python
from arize._generated.api_client.models.update_custom_baseline_config_input import UpdateCustomBaselineConfigInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateCustomBaselineConfigInput from a JSON string
update_custom_baseline_config_input_instance = UpdateCustomBaselineConfigInput.from_json(json)
# print the JSON string representation of the object
print(UpdateCustomBaselineConfigInput.to_json())

# convert the object into a dict
update_custom_baseline_config_input_dict = update_custom_baseline_config_input_instance.to_dict()
# create an instance of UpdateCustomBaselineConfigInput from a dict
update_custom_baseline_config_input_from_dict = UpdateCustomBaselineConfigInput.from_dict(update_custom_baseline_config_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


