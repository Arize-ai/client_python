# CreateLlmConfig


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**is_function_calling_enabled** | **bool** | Enable function and tool calling. Defaults to true. | [optional] 
**provider** | **str** | Discriminator identifying the Azure OpenAI provider. | 
**api_key** | **str** | Azure OpenAI API key. Write-only and optional. | 
**base_url** | **str** | Azure OpenAI endpoint URL, such as https://my-resource.openai.azure.com. | 
**auth** | [**CreateCustomAuth**](CreateCustomAuth.md) |  | 
**is_default_models_enabled** | **bool** | Enable Arize&#39;s default model catalog. Defaults to false. | [optional] 
**model_names** | **List[str]** | Custom Azure OpenAI deployment names. Leading and trailing whitespace is trimmed. A name cannot be empty, &#x60;.&#x60;, or &#x60;..&#x60;. It cannot contain slashes, backslashes, &#x60;%&#x60;, &#x60;?&#x60;, &#x60;#&#x60;, ASCII spaces, or control characters. | [optional] 
**headers** | **Dict[str, str]** | Additional request headers. Values are write-only. The serialized header map must not exceed 8,175 bytes. | [optional] 
**client_certificate** | [**CreateClientCertificateInput**](CreateClientCertificateInput.md) | TLS client certificate to present to the endpoint (mTLS). Defaults to none. | [optional] 
**project_id** | **str** | GCP project ID Arize accesses Vertex through. | 
**location** | **str** | GCP region (e.g. us-central1). | 
**project_access_label** | **str** | Label used to verify Arize&#39;s access to the GCP project. | 
**account_id** | **str** | The 32-character Cloudflare account ID. | 

## Example

```python
from arize._generated.api_client.models.create_llm_config import CreateLlmConfig

# TODO update the JSON string below
json = "{}"
# create an instance of CreateLlmConfig from a JSON string
create_llm_config_instance = CreateLlmConfig.from_json(json)
# print the JSON string representation of the object
print(CreateLlmConfig.to_json())

# convert the object into a dict
create_llm_config_dict = create_llm_config_instance.to_dict()
# create an instance of CreateLlmConfig from a dict
create_llm_config_from_dict = CreateLlmConfig.from_dict(create_llm_config_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


