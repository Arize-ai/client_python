# UpdateLlmConfig

Partial LLM config for PATCH. `provider` is immutable; if present it must match the stored value. Invalid provider/field combinations return 422. An empty config or a config containing only `provider` must accompany a `name` or `scopings` update.  Provider-specific fields: - `api_key`: all except `AWS_BEDROCK`, `VERTEX_AI` - `is_function_calling_enabled`: all except `AWS_BEDROCK`, `VERTEX_AI`, `TYPE_SAFE_AI`, `PERPLEXITY`, `CLOUDFLARE` - `auth`: `AWS_BEDROCK`, `CUSTOM` - `base_url`: `ANTHROPIC`, `AZURE_OPEN_AI`, `CUSTOM`, `LITELLM`, `NVIDIA_NIM` - `headers`: `AZURE_OPEN_AI`, `CUSTOM`, `LITELLM`, `NVIDIA_NIM` - `is_default_models_enabled`: `AWS_BEDROCK`, `AZURE_OPEN_AI`, `CUSTOM`, `DEEP_SEEK`, `FIREWORKS`, `NVIDIA_NIM`, `TOGETHER_AI` - `model_names`: `AWS_BEDROCK`, `AZURE_OPEN_AI`, `CUSTOM`, `DEEP_SEEK`, `FIREWORKS`, `LITELLM`, `NVIDIA_NIM`, `TOGETHER_AI` - `project_id`, `location`, `project_access_label`: `VERTEX_AI` only - `account_id`: `CLOUDFLARE` only - `client_certificate`: `CUSTOM` only (null is accepted and ignored for other providers)  `TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` integrations are used only by Decision Judge evaluators. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**provider** | [**LlmIntegrationProvider**](LlmIntegrationProvider.md) |  | [optional] 
**api_key** | **str** | Rotate the API key with a non-blank value. Omit to keep unchanged. &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, and &#x60;NVIDIA_NIM&#x60; accept null to clear it. Other providers that accept API keys require a key and reject null with 422. &#x60;AWS_BEDROCK&#x60; rotates bearer tokens via &#x60;auth&#x60;, and &#x60;VERTEX_AI&#x60; does not accept API keys. For &#x60;CUSTOM&#x60;, provide either &#x60;api_key&#x60; or &#x60;auth&#x60;. | [optional] 
**is_function_calling_enabled** | **bool** | Enable or disable function/tool calling. Omit to keep unchanged. Not valid for &#x60;AWS_BEDROCK&#x60;, &#x60;VERTEX_AI&#x60;, &#x60;TYPE_SAFE_AI&#x60;, &#x60;PERPLEXITY&#x60;, or &#x60;CLOUDFLARE&#x60;. | [optional] 
**auth** | [**UpdateLlmAuth**](UpdateLlmAuth.md) |  | [optional] 
**base_url** | **str** | (&#x60;ANTHROPIC&#x60;, &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, &#x60;LITELLM&#x60;, and &#x60;NVIDIA_NIM&#x60; only) New endpoint URL. A supplied string must contain a non-whitespace character. For &#x60;NVIDIA_NIM&#x60; and &#x60;ANTHROPIC&#x60; the field is optional on the resource, so null clears it (falling back to the provider default endpoint). For &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, and &#x60;LITELLM&#x60;, null returns 422. Omit to keep the current URL. Older Azure OpenAI integrations without a URL must supply one when updating. When changing the URL for Azure OpenAI, re-enter or clear stored credentials. | [optional] 
**headers** | **Dict[str, str]** | (&#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, &#x60;LITELLM&#x60;, and &#x60;NVIDIA_NIM&#x60; only) Replaces the configured custom request headers: the provided map becomes the full header set. Pass null to clear all headers. Omit to keep unchanged. Write-only; names are exposed as &#x60;header_names&#x60; on read. The serialized header map must not exceed 8,175 bytes. | [optional] 
**is_default_models_enabled** | **bool** | (&#x60;AWS_BEDROCK&#x60;, &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, &#x60;DEEP_SEEK&#x60;, &#x60;FIREWORKS&#x60;, &#x60;NVIDIA_NIM&#x60;, and &#x60;TOGETHER_AI&#x60; only) Enable or disable Arize&#39;s default model catalog. For &#x60;AWS_BEDROCK&#x60;, &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, and &#x60;NVIDIA_NIM&#x60; the effective config must keep at least one model source or the request is rejected with 422. Omit to keep unchanged. | [optional] 
**model_names** | **List[str]** | (&#x60;AWS_BEDROCK&#x60;, &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, &#x60;DEEP_SEEK&#x60;, &#x60;FIREWORKS&#x60;, &#x60;LITELLM&#x60;, &#x60;NVIDIA_NIM&#x60;, and &#x60;TOGETHER_AI&#x60; only) Replaces the custom model list. Supplied names must be non-empty. Azure OpenAI uses the same deployment name rules as the create config. For &#x60;AWS_BEDROCK&#x60;, &#x60;AZURE_OPEN_AI&#x60;, &#x60;CUSTOM&#x60;, and &#x60;NVIDIA_NIM&#x60; the effective config must keep at least one model source or the request is rejected with 422; &#x60;FIREWORKS&#x60;, &#x60;LITELLM&#x60;, &#x60;TOGETHER_AI&#x60;, and &#x60;DEEP_SEEK&#x60; resolve models from the provider, so the list may be emptied. Omit to keep unchanged. | [optional] 
**project_id** | **str** | (&#x60;VERTEX_AI&#x60; only) New GCP project ID. Required on the resource, so it may be changed but never cleared; omitted fields keep their stored values (per-scalar deep-merge). | [optional] 
**location** | **str** | (&#x60;VERTEX_AI&#x60; only) New GCP region. Required on the resource, so it may be changed but never cleared; omitted fields keep their stored values (per-scalar deep-merge). | [optional] 
**project_access_label** | **str** | (&#x60;VERTEX_AI&#x60; only) New project-access label. Required on the resource, so it may be changed but never cleared; omitted fields keep their stored values (per-scalar deep-merge). | [optional] 
**account_id** | **str** | (&#x60;CLOUDFLARE&#x60; only) New 32-character Cloudflare account ID. Required on the resource, so it may be changed but never cleared. Omit to keep unchanged. | [optional] 
**client_certificate** | [**UpdateClientCertificateInput**](UpdateClientCertificateInput.md) | (&#x60;CUSTOM&#x60; only) Sets the TLS client certificate (mTLS). Omit to keep the stored certificate; pass null to delete it. To change only the scope flags, send them without &#x60;certificate_pem&#x60; and &#x60;private_key_pem&#x60;. When &#x60;auth&#x60; changes away from &#x60;OAUTH2_CLIENT_CREDENTIALS&#x60;, the token-endpoint scope turns off, and a certificate used only for the token endpoint is deleted. An object for another provider returns &#x60;422&#x60;; null is accepted and ignored. | [optional] 

## Example

```python
from arize._generated.api_client.models.update_llm_config import UpdateLlmConfig

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateLlmConfig from a JSON string
update_llm_config_instance = UpdateLlmConfig.from_json(json)
# print the JSON string representation of the object
print(UpdateLlmConfig.to_json())

# convert the object into a dict
update_llm_config_dict = update_llm_config_instance.to_dict()
# create an instance of UpdateLlmConfig from a dict
update_llm_config_from_dict = UpdateLlmConfig.from_dict(update_llm_config_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


