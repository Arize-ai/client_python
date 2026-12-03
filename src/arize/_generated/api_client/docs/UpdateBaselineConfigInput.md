# UpdateBaselineConfigInput

The comparison dataset sent to `PATCH /v2/monitors/{monitor_id}`. `type` must match the monitor's stored comparison dataset. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Keep comparing against the monitor&#39;s current model baseline. | 
**filters** | [**List[UpdateMonitorFilterInput]**](UpdateMonitorFilterInput.md) | Filters narrowing the comparison dataset, on fields in the project&#39;s production data. Omitting the list removes every stored filter, so send the list a &#x60;GET&#x60; returns to keep them. A list equal to the one a &#x60;GET&#x60; returns keeps every stored filter. A changed list removes each stored filter it does not send, including one a &#x60;GET&#x60; does not show. A list that adds a filter holds at most 25, and a filter it adds must not repeat an earlier entry. | [optional] 
**window** | [**UpdateCustomBaselineWindowInput**](UpdateCustomBaselineWindowInput.md) |  | 
**model_versions** | **List[str]** | External model version IDs the comparison dataset is limited to. Omitting the list removes every stored version, so the comparison dataset covers every version. Send the list a &#x60;GET&#x60; returns to keep them. A list equal to the one a &#x60;GET&#x60; returns keeps the stored versions. A changed list replaces them and keeps each version a &#x60;GET&#x60; shows as stored. Every other version must be an existing version of the project that the list does not repeat, and a list that adds one holds at most 100. A changed list returns &#x60;422&#x60; for a monitor whose comparison dataset stores its versions on its filters, which a &#x60;GET&#x60; shows in both &#x60;baseline_config.filters&#x60; and &#x60;baseline_config.model_versions&#x60;. On such a monitor, a request that omits the list returns &#x60;422&#x60; too.  | [optional] 

## Example

```python
from arize._generated.api_client.models.update_baseline_config_input import UpdateBaselineConfigInput

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateBaselineConfigInput from a JSON string
update_baseline_config_input_instance = UpdateBaselineConfigInput.from_json(json)
# print the JSON string representation of the object
print(UpdateBaselineConfigInput.to_json())

# convert the object into a dict
update_baseline_config_input_dict = update_baseline_config_input_instance.to_dict()
# create an instance of UpdateBaselineConfigInput from a dict
update_baseline_config_input_from_dict = UpdateBaselineConfigInput.from_dict(update_baseline_config_input_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


