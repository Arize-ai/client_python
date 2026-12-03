# CreateAzureOpenAiConfig

Create config for an Azure OpenAI LLM integration. Supply the endpoint URL and at least one model source by enabling the default catalog or providing deployment names. API keys and request header values are write-only.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**provider** | **str** | Discriminator identifying the Azure OpenAI provider. | 
**base_url** | **str** | Azure OpenAI endpoint URL, such as https://my-resource.openai.azure.com. | 
**api_key** | **str** | Azure OpenAI API key. Write-only and optional. | [optional] 
**headers** | **Dict[str, str]** | Additional request headers. Values are write-only. The serialized header map must not exceed 8,175 bytes. | [optional] 
**is_default_models_enabled** | **bool** | Enable Arize&#39;s default model catalog. Defaults to false. | [optional] 
**model_names** | **List[str]** | Custom Azure OpenAI deployment names. Leading and trailing whitespace is trimmed. A name cannot be empty, &#x60;.&#x60;, or &#x60;..&#x60;. It cannot contain slashes, backslashes, &#x60;%&#x60;, &#x60;?&#x60;, &#x60;#&#x60;, ASCII spaces, or control characters. | [optional] 
**is_function_calling_enabled** | **bool** | Enable function and tool calling. Defaults to true. | [optional] 

## Example

```python
from arize._generated.api_client.models.create_azure_open_ai_config import CreateAzureOpenAiConfig

# TODO update the JSON string below
json = "{}"
# create an instance of CreateAzureOpenAiConfig from a JSON string
create_azure_open_ai_config_instance = CreateAzureOpenAiConfig.from_json(json)
# print the JSON string representation of the object
print(CreateAzureOpenAiConfig.to_json())

# convert the object into a dict
create_azure_open_ai_config_dict = create_azure_open_ai_config_instance.to_dict()
# create an instance of CreateAzureOpenAiConfig from a dict
create_azure_open_ai_config_from_dict = CreateAzureOpenAiConfig.from_dict(create_azure_open_ai_config_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


