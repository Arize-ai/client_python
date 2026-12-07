# TriggerIntegrationTestRequest

Parameters for testing a saved integration. The integration's stored credentials and configuration are used; they cannot be overridden.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**space_id** | **str** | The ID of the space to run the test in. The integration must be available in this space, and you need permission to run models in it. | 
**model** | **str** | The model name to send the test request to. | 

## Example

```python
from arize._generated.api_client.models.trigger_integration_test_request import TriggerIntegrationTestRequest

# TODO update the JSON string below
json = "{}"
# create an instance of TriggerIntegrationTestRequest from a JSON string
trigger_integration_test_request_instance = TriggerIntegrationTestRequest.from_json(json)
# print the JSON string representation of the object
print(TriggerIntegrationTestRequest.to_json())

# convert the object into a dict
trigger_integration_test_request_dict = trigger_integration_test_request_instance.to_dict()
# create an instance of TriggerIntegrationTestRequest from a dict
trigger_integration_test_request_from_dict = TriggerIntegrationTestRequest.from_dict(trigger_integration_test_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


