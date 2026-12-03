# AzureOpenAiConfig

Config for an Azure OpenAI LLM integration.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**provider** | **str** | Discriminator identifying the Azure OpenAI provider. | 
**base_url** | **str** | Azure OpenAI endpoint URL. Null for older integrations without an endpoint. | 
**has_api_key** | **bool** | Whether an API key is configured. The key is write-only. | 
**header_names** | **List[str]** | Names of the configured request headers. Header values are write-only. | 
**is_default_models_enabled** | **bool** | Whether Arize&#39;s default model catalog is enabled. | 
**model_names** | **List[str]** | Custom Azure OpenAI deployment names configured on this integration. | 
**is_function_calling_enabled** | **bool** | Whether function and tool calling is enabled. | 

## Example

```python
from arize._generated.api_client.models.azure_open_ai_config import AzureOpenAiConfig

# TODO update the JSON string below
json = "{}"
# create an instance of AzureOpenAiConfig from a JSON string
azure_open_ai_config_instance = AzureOpenAiConfig.from_json(json)
# print the JSON string representation of the object
print(AzureOpenAiConfig.to_json())

# convert the object into a dict
azure_open_ai_config_dict = azure_open_ai_config_instance.to_dict()
# create an instance of AzureOpenAiConfig from a dict
azure_open_ai_config_from_dict = AzureOpenAiConfig.from_dict(azure_open_ai_config_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


