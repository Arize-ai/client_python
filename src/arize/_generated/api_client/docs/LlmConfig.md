# LlmConfig

Per-provider LLM config, discriminated by `provider`.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**is_function_calling_enabled** | **bool** | Whether function and tool calling is enabled. | 
**provider** | **str** | Discriminator identifying the Azure OpenAI provider. | 
**has_api_key** | **bool** | Whether an API key is configured. The key is write-only. | 
**base_url** | **str** | Azure OpenAI endpoint URL. Null for older integrations without an endpoint. | 
**is_default_models_enabled** | **bool** | Whether Arize&#39;s default model catalog is enabled. | 
**model_names** | **List[str]** | Custom Azure OpenAI deployment names configured on this integration. | 
**auth** | [**CustomAuth**](CustomAuth.md) |  | 
**header_names** | **List[str]** | Names of the configured request headers. Header values are write-only. | 
**client_certificate** | [**ClientCertificate**](ClientCertificate.md) | TLS client certificate presented to the endpoint (mTLS). Null when none is configured. | 
**project_id** | **str** | GCP project ID Arize accesses Vertex through. | 
**location** | **str** | GCP region (e.g. us-central1). | 
**project_access_label** | **str** | Label used to verify Arize&#39;s access to the GCP project. | 
**account_id** | **str** | The 32-character Cloudflare account ID. | 

## Example

```python
from arize._generated.api_client.models.llm_config import LlmConfig

# TODO update the JSON string below
json = "{}"
# create an instance of LlmConfig from a JSON string
llm_config_instance = LlmConfig.from_json(json)
# print the JSON string representation of the object
print(LlmConfig.to_json())

# convert the object into a dict
llm_config_dict = llm_config_instance.to_dict()
# create an instance of LlmConfig from a dict
llm_config_from_dict = LlmConfig.from_dict(llm_config_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


