# TriggerIntegrationTestResponse

The outcome of a test request to an integration's provider.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**success** | **bool** | Whether the test request to the provider succeeded. | 
**error_message** | **str** | Why the test failed. &#x60;null&#x60; when the test succeeded. | 

## Example

```python
from arize._generated.api_client.models.trigger_integration_test_response import TriggerIntegrationTestResponse

# TODO update the JSON string below
json = "{}"
# create an instance of TriggerIntegrationTestResponse from a JSON string
trigger_integration_test_response_instance = TriggerIntegrationTestResponse.from_json(json)
# print the JSON string representation of the object
print(TriggerIntegrationTestResponse.to_json())

# convert the object into a dict
trigger_integration_test_response_dict = trigger_integration_test_response_instance.to_dict()
# create an instance of TriggerIntegrationTestResponse from a dict
trigger_integration_test_response_from_dict = TriggerIntegrationTestResponse.from_dict(trigger_integration_test_response_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


