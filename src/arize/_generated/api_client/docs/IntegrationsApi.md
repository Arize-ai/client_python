# arize._generated.api_client.IntegrationsApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**create_integration**](IntegrationsApi.md#create_integration) | **POST** /v2/integrations | Create an integration
[**delete_integration**](IntegrationsApi.md#delete_integration) | **DELETE** /v2/integrations/{integration_id} | Delete an integration
[**get_integration**](IntegrationsApi.md#get_integration) | **GET** /v2/integrations/{integration_id} | Get an integration
[**list_integrations**](IntegrationsApi.md#list_integrations) | **GET** /v2/integrations | List integrations
[**test_integration**](IntegrationsApi.md#test_integration) | **POST** /v2/integrations/{integration_id}/test | Test an integration
[**update_integration**](IntegrationsApi.md#update_integration) | **PATCH** /v2/integrations/{integration_id} | Update an integration


# **create_integration**
> Integration create_integration(create_integration_request)

Create an integration

Create a new integration. The `type` field selects the config shape;
for `LLM`, `config.provider` selects the per-provider config.
Supported types: `LLM`, `AGENT`, `EVALUATOR`.

**Payload Requirements**
- `type`, `name`, and `config` are required.
- `name` must be unique within the account. `LLM` names are unique among
  LLM integrations; `AGENT` and `EVALUATOR` names share the same remote
  endpoint integration namespace.
- Server-set fields (`id`, `created_at`, `updated_at`) are not accepted on input.
- `scopings` defaults to account-wide visibility when omitted.
- For `type: LLM`, supplied API keys and endpoint URLs must contain at
  least one non-whitespace character.
- For `type: EVALUATOR`, `config.endpoint` and `config.input_schema` are
  required. `config.headers` is optional (omit means no headers; pass `null`
  or `{}` on PATCH to clear them). `config.headers` is encrypted at rest and
  never returned — reads surface `has_headers` instead.
- `type: EVALUATOR` requires the remote evaluators feature to be enabled for
  the account. If not enabled the request returns `403`.
- `config.account_id` applies to CLOUDFLARE and
  `config.client_certificate` applies to CUSTOM. A well-formed value
  for either field on another provider returns `422`.
- `config.provider` `TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` create
  integrations that are used only by Decision Judge evaluators. They take
  `api_key` only (plus `account_id` for `CLOUDFLARE`). Undeclared config
  fields return `400`. Creating one also returns `400` when this deployment has
  not enabled the provider. That is a deployment setting, separate from
  the account's Decision Judge access that the evaluator and task
  endpoints report as `403`.

**Valid example** (`type: EVALUATOR`)
```json
{
  "type": "EVALUATOR",
  "name": "My remote evaluator",
  "config": {
    "endpoint": "https://eval.example.com/evaluate",
    "input_schema": { "type": "object" }
  }
}
```

**Invalid example** (missing required `config.endpoint`)
```json
{
  "type": "EVALUATOR",
  "name": "My remote evaluator",
  "config": {
    "input_schema": { "type": "object" }
  }
}
```
Example `400` response (the `detail` text can vary)
```json
{
  "status": 400,
  "title": "Bad Request",
  "type": "https://arize.com/docs/ax/rest-reference/errors#invalid-request",
  "detail": "config.endpoint: Invalid input: expected string, received undefined"
}
```

**Invalid example** (missing required `config`)
```json
{
  "type": "EVALUATOR",
  "name": "My remote evaluator"
}
```
Example `400` response (the `detail` text can vary)
```json
{
  "status": 400,
  "title": "Bad Request",
  "type": "https://arize.com/docs/ax/rest-reference/errors#invalid-request",
  "detail": "config: Invalid input: expected object, received undefined"
}
```


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_integration_request import CreateIntegrationRequest
from arize._generated.api_client.models.integration import Integration
from arize._generated.api_client.rest import ApiException
from pprint import pprint

# Defining the host is optional and defaults to https://api.arize.com
# See configuration.py for a list of all supported configuration parameters.
configuration = arize._generated.api_client.Configuration(
    host = "https://api.arize.com"
)

# The client must configure the authentication and authorization parameters
# in accordance with the API server security policy.
# Examples for each auth method are provided below, use the example that
# satisfies your auth use case.

# Configure Bearer authorization (<api-key>): bearerAuth
configuration = arize._generated.api_client.Configuration(
    access_token = os.environ["BEARER_TOKEN"]
)

# Enter a context with an instance of the API client
with arize._generated.api_client.ApiClient(configuration) as api_client:
    # Create an instance of the API class
    api_instance = arize._generated.api_client.IntegrationsApi(api_client)
    create_integration_request = {"type":"LLM","name":"Production OpenAI","config":{"provider":"OPEN_AI","api_key":"sk-abc123..."}} # CreateIntegrationRequest | Create a new integration. The `type` field selects the config shape; for `LLM`, `config.provider` selects the per-provider config.  **Payload Requirements** - `type`, `name`, and `config` are required. - `name` must be unique within the account. `LLM` names are unique among   LLM integrations; `AGENT` and `EVALUATOR` names share the same remote   endpoint integration namespace. - `scopings` defaults to account-wide visibility when omitted. - A well-formed `config.account_id` on a provider other than CLOUDFLARE   or `config.client_certificate` on a provider other than CUSTOM returns   `422`. - Type- and provider-specific rules (required fields, defaults, write-only   secrets) are documented on each config schema: see the per-provider   members of `CreateLlmConfig` for `type: LLM`, `CreateAgentConfig`   for `type: AGENT`, and `CreateEvaluatorIntegrationConfigInput`   for `type: EVALUATOR`.  **Valid example** ```json {   \"type\": \"LLM\",   \"name\": \"Production OpenAI\",   \"config\": {     \"provider\": \"OPEN_AI\",     \"api_key\": \"sk-abc123...\"   } } ```  **Invalid example** (missing required `config`) ```json {   \"type\": \"LLM\",   \"name\": \"Bad Integration\" } ``` Example `400` response (the `detail` text can vary) ```json {   \"status\": 400,   \"title\": \"Bad Request\",   \"type\": \"https://arize.com/docs/ax/rest-reference/errors#invalid-request\",   \"detail\": \"config: Invalid input: expected object, received undefined\" } ```  **Invalid example** (missing required `config.provider` for `type: LLM`) ```json {   \"type\": \"LLM\",   \"name\": \"Bad Integration\",   \"config\": {} } ``` Example `400` response (the `detail` text can vary) ```json {   \"status\": 400,   \"title\": \"Bad Request\",   \"type\": \"https://arize.com/docs/ax/rest-reference/errors#invalid-request\",   \"detail\": \"config.provider: Invalid discriminator value. Expected 'OPEN_AI' | 'AZURE_OPEN_AI' | 'ANTHROPIC' | 'GEMINI' | 'AWS_BEDROCK' | 'CUSTOM' | 'VERTEX_AI' | 'NVIDIA_NIM' | 'LITELLM' | 'FIREWORKS' | 'TOGETHER_AI' | 'DEEP_SEEK' | 'TYPE_SAFE_AI' | 'PERPLEXITY' | 'CLOUDFLARE'\" } ``` 

    try:
        # Create an integration
        api_response = api_instance.create_integration(create_integration_request)
        print("The response of IntegrationsApi->create_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling IntegrationsApi->create_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_integration_request** | [**CreateIntegrationRequest**](CreateIntegrationRequest.md)| Create a new integration. The &#x60;type&#x60; field selects the config shape; for &#x60;LLM&#x60;, &#x60;config.provider&#x60; selects the per-provider config.  **Payload Requirements** - &#x60;type&#x60;, &#x60;name&#x60;, and &#x60;config&#x60; are required. - &#x60;name&#x60; must be unique within the account. &#x60;LLM&#x60; names are unique among   LLM integrations; &#x60;AGENT&#x60; and &#x60;EVALUATOR&#x60; names share the same remote   endpoint integration namespace. - &#x60;scopings&#x60; defaults to account-wide visibility when omitted. - A well-formed &#x60;config.account_id&#x60; on a provider other than CLOUDFLARE   or &#x60;config.client_certificate&#x60; on a provider other than CUSTOM returns   &#x60;422&#x60;. - Type- and provider-specific rules (required fields, defaults, write-only   secrets) are documented on each config schema: see the per-provider   members of &#x60;CreateLlmConfig&#x60; for &#x60;type: LLM&#x60;, &#x60;CreateAgentConfig&#x60;   for &#x60;type: AGENT&#x60;, and &#x60;CreateEvaluatorIntegrationConfigInput&#x60;   for &#x60;type: EVALUATOR&#x60;.  **Valid example** &#x60;&#x60;&#x60;json {   \&quot;type\&quot;: \&quot;LLM\&quot;,   \&quot;name\&quot;: \&quot;Production OpenAI\&quot;,   \&quot;config\&quot;: {     \&quot;provider\&quot;: \&quot;OPEN_AI\&quot;,     \&quot;api_key\&quot;: \&quot;sk-abc123...\&quot;   } } &#x60;&#x60;&#x60;  **Invalid example** (missing required &#x60;config&#x60;) &#x60;&#x60;&#x60;json {   \&quot;type\&quot;: \&quot;LLM\&quot;,   \&quot;name\&quot;: \&quot;Bad Integration\&quot; } &#x60;&#x60;&#x60; Example &#x60;400&#x60; response (the &#x60;detail&#x60; text can vary) &#x60;&#x60;&#x60;json {   \&quot;status\&quot;: 400,   \&quot;title\&quot;: \&quot;Bad Request\&quot;,   \&quot;type\&quot;: \&quot;https://arize.com/docs/ax/rest-reference/errors#invalid-request\&quot;,   \&quot;detail\&quot;: \&quot;config: Invalid input: expected object, received undefined\&quot; } &#x60;&#x60;&#x60;  **Invalid example** (missing required &#x60;config.provider&#x60; for &#x60;type: LLM&#x60;) &#x60;&#x60;&#x60;json {   \&quot;type\&quot;: \&quot;LLM\&quot;,   \&quot;name\&quot;: \&quot;Bad Integration\&quot;,   \&quot;config\&quot;: {} } &#x60;&#x60;&#x60; Example &#x60;400&#x60; response (the &#x60;detail&#x60; text can vary) &#x60;&#x60;&#x60;json {   \&quot;status\&quot;: 400,   \&quot;title\&quot;: \&quot;Bad Request\&quot;,   \&quot;type\&quot;: \&quot;https://arize.com/docs/ax/rest-reference/errors#invalid-request\&quot;,   \&quot;detail\&quot;: \&quot;config.provider: Invalid discriminator value. Expected &#39;OPEN_AI&#39; | &#39;AZURE_OPEN_AI&#39; | &#39;ANTHROPIC&#39; | &#39;GEMINI&#39; | &#39;AWS_BEDROCK&#39; | &#39;CUSTOM&#39; | &#39;VERTEX_AI&#39; | &#39;NVIDIA_NIM&#39; | &#39;LITELLM&#39; | &#39;FIREWORKS&#39; | &#39;TOGETHER_AI&#39; | &#39;DEEP_SEEK&#39; | &#39;TYPE_SAFE_AI&#39; | &#39;PERPLEXITY&#39; | &#39;CLOUDFLARE&#39;\&quot; } &#x60;&#x60;&#x60;  | 

### Return type

[**Integration**](Integration.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | An integration object. |  -  |
**400** | Invalid request. When uploaded client certificate material is rejected, &#x60;code&#x60; says why. |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | The integration configuration failed validation. |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_integration**
> delete_integration(integration_id)

Delete an integration

Delete an integration by its ID. This operation is irreversible.

A `type: EVALUATOR` integration that is still referenced by one or more
active remote evaluators returns `409`. Delete or repoint those evaluators
first.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.rest import ApiException
from pprint import pprint

# Defining the host is optional and defaults to https://api.arize.com
# See configuration.py for a list of all supported configuration parameters.
configuration = arize._generated.api_client.Configuration(
    host = "https://api.arize.com"
)

# The client must configure the authentication and authorization parameters
# in accordance with the API server security policy.
# Examples for each auth method are provided below, use the example that
# satisfies your auth use case.

# Configure Bearer authorization (<api-key>): bearerAuth
configuration = arize._generated.api_client.Configuration(
    access_token = os.environ["BEARER_TOKEN"]
)

# Enter a context with an instance of the API client
with arize._generated.api_client.ApiClient(configuration) as api_client:
    # Create an instance of the API class
    api_instance = arize._generated.api_client.IntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique integration identifier.

    try:
        # Delete an integration
        api_instance.delete_integration(integration_id)
    except Exception as e:
        print("Exception when calling IntegrationsApi->delete_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique integration identifier. | 

### Return type

void (empty response body)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**204** | Integration successfully deleted. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_integration**
> Integration get_integration(integration_id)

Get an integration

Get a specific integration by its ID.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.integration import Integration
from arize._generated.api_client.rest import ApiException
from pprint import pprint

# Defining the host is optional and defaults to https://api.arize.com
# See configuration.py for a list of all supported configuration parameters.
configuration = arize._generated.api_client.Configuration(
    host = "https://api.arize.com"
)

# The client must configure the authentication and authorization parameters
# in accordance with the API server security policy.
# Examples for each auth method are provided below, use the example that
# satisfies your auth use case.

# Configure Bearer authorization (<api-key>): bearerAuth
configuration = arize._generated.api_client.Configuration(
    access_token = os.environ["BEARER_TOKEN"]
)

# Enter a context with an instance of the API client
with arize._generated.api_client.ApiClient(configuration) as api_client:
    # Create an instance of the API class
    api_instance = arize._generated.api_client.IntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique integration identifier.

    try:
        # Get an integration
        api_response = api_instance.get_integration(integration_id)
        print("The response of IntegrationsApi->get_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling IntegrationsApi->get_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique integration identifier. | 

### Return type

[**Integration**](Integration.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An integration object. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_integrations**
> ListIntegrationsResponse list_integrations(type=type, provider=provider, space_id=space_id, space_name=space_name, name=name, limit=limit, cursor=cursor)

List integrations

List integrations the user has access to, ordered by creation time
(newest first). By default the list returns only `LLM` and `AGENT`
integrations so clients that recognize those types can read every item.
Pass `type=EVALUATOR` to retrieve evaluator integrations. Each item
includes its `type` and each LLM integration includes `config.provider`.
Keep the same filters when following `next_cursor`. Start from the
first page after changing a filter. An invalid cursor or one with an
incompatible integration type returns `400`. Changing the name,
provider, or space filter can skip matching rows without an error.

Use `provider` to return only `LLM` integrations of one provider.
Pass `provider=AZURE_OPEN_AI` to list Azure OpenAI integrations.
`TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` integrations are used only
by Decision Judge evaluators and also require an explicit provider filter.
A page can contain fewer than `limit` integrations, or none, while
`pagination.has_more` is `true`. Integrations with missing or invalid
required provider configuration may be omitted. Follow `next_cursor`
until `has_more` is `false`. The final page returns `next_cursor: null`.

Integrations are owned at the account level but carry visibility scopings
(account-wide, organization, or space). `space_id` / `space_name` filter
the list to integrations visible in a given space. The list contains
only the types the caller has permission to read. When no type is
readable the request fails with `403` — or `404` when a `space_id`
filter references a space outside the caller's visibility.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.integration_type import IntegrationType
from arize._generated.api_client.models.list_integrations_response import ListIntegrationsResponse
from arize._generated.api_client.models.llm_integration_provider import LlmIntegrationProvider
from arize._generated.api_client.rest import ApiException
from pprint import pprint

# Defining the host is optional and defaults to https://api.arize.com
# See configuration.py for a list of all supported configuration parameters.
configuration = arize._generated.api_client.Configuration(
    host = "https://api.arize.com"
)

# The client must configure the authentication and authorization parameters
# in accordance with the API server security policy.
# Examples for each auth method are provided below, use the example that
# satisfies your auth use case.

# Configure Bearer authorization (<api-key>): bearerAuth
configuration = arize._generated.api_client.Configuration(
    access_token = os.environ["BEARER_TOKEN"]
)

# Enter a context with an instance of the API client
with arize._generated.api_client.ApiClient(configuration) as api_client:
    # Create an instance of the API class
    api_instance = arize._generated.api_client.IntegrationsApi(api_client)
    type = arize._generated.api_client.IntegrationType() # IntegrationType | Filter the list to a single integration type. When omitted, `LLM` and `AGENT` integrations are returned; `EVALUATOR` integrations must be requested explicitly with `type=EVALUATOR`. Each item carries its `type` for client-side discrimination. (optional)
    provider = arize._generated.api_client.LlmIntegrationProvider() # LlmIntegrationProvider | Return only `LLM` integrations of this provider. This implies `type=LLM`. Any other type returns `400`. Without a provider filter, the default LLM providers are `OPEN_AI`, `ANTHROPIC`, `GEMINI`, `AWS_BEDROCK`, `CUSTOM`, `VERTEX_AI`, `NVIDIA_NIM`, `LITELLM`, `FIREWORKS`, `TOGETHER_AI`, and `DEEP_SEEK`. Other supported providers require an explicit filter. (optional)
    space_id = 'U3BhY2U6MTIzNDU=' # str | Filter search results to a particular space ID (optional)
    space_name = 'my-space' # str | Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  (optional)
    name = 'production' # str | Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, `name=prod` matches \"production\", \"my-prod-dataset\", etc. If omitted, no name filtering is applied and all resources are returned.  (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List integrations
        api_response = api_instance.list_integrations(type=type, provider=provider, space_id=space_id, space_name=space_name, name=name, limit=limit, cursor=cursor)
        print("The response of IntegrationsApi->list_integrations:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling IntegrationsApi->list_integrations: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **type** | [**IntegrationType**](.md)| Filter the list to a single integration type. When omitted, &#x60;LLM&#x60; and &#x60;AGENT&#x60; integrations are returned; &#x60;EVALUATOR&#x60; integrations must be requested explicitly with &#x60;type&#x3D;EVALUATOR&#x60;. Each item carries its &#x60;type&#x60; for client-side discrimination. | [optional] 
 **provider** | [**LlmIntegrationProvider**](.md)| Return only &#x60;LLM&#x60; integrations of this provider. This implies &#x60;type&#x3D;LLM&#x60;. Any other type returns &#x60;400&#x60;. Without a provider filter, the default LLM providers are &#x60;OPEN_AI&#x60;, &#x60;ANTHROPIC&#x60;, &#x60;GEMINI&#x60;, &#x60;AWS_BEDROCK&#x60;, &#x60;CUSTOM&#x60;, &#x60;VERTEX_AI&#x60;, &#x60;NVIDIA_NIM&#x60;, &#x60;LITELLM&#x60;, &#x60;FIREWORKS&#x60;, &#x60;TOGETHER_AI&#x60;, and &#x60;DEEP_SEEK&#x60;. Other supported providers require an explicit filter. | [optional] 
 **space_id** | **str**| Filter search results to a particular space ID | [optional] 
 **space_name** | **str**| Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  | [optional] 
 **name** | **str**| Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, &#x60;name&#x3D;prod&#x60; matches \&quot;production\&quot;, \&quot;my-prod-dataset\&quot;, etc. If omitted, no name filtering is applied and all resources are returned.  | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListIntegrationsResponse**](ListIntegrationsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | A paginated, polymorphic list of integrations. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **test_integration**
> TriggerIntegrationTestResponse test_integration(integration_id, trigger_integration_test_request)

Test an integration

Send a small test request to the integration's provider using the
integration's saved credentials and configuration, and report the outcome.
Use this to verify an integration works before relying on it. Only
`LLM` integrations can be tested; any other integration type returns `404`.

A 200 response means the test ran — check `success` and `error_message`
in the body for the provider's actual outcome. A 404 means the
integration or space was not found, or the integration is not available
in that space. A 403 means you do not have permission to run models in
the space. SDK and CLI callers who supply an integration name also
need permission to list AI providers in that space to resolve the name.
Supply the integration ID to skip that lookup.

**Payload Requirements**
- A missing or invalid `space_id` returns `400`.
- For an authorized request, a missing or non-string `model` returns `400`.
  A string outside the allowed length of 1 to 256 characters after trimming
  whitespace returns `422`.
- No other fields are accepted. The integration's stored credentials and
  configuration are used by the server and cannot be overridden or
  returned; requests that include fields such as `api_key` or `base_url`
  return `400`.

**Valid example**
```json
{
  "space_id": "U3BhY2U6MTIzOmFiYw==",
  "model": "gpt-4o"
}
```

**Invalid example** (credentials cannot be supplied)
```json
{
  "space_id": "U3BhY2U6MTIzOmFiYw==",
  "model": "gpt-4o",
  "api_key": "sk-..."
}
```
Example `400` response (the `detail` text can vary)
```json
{
  "status": 400,
  "title": "Bad Request",
  "type": "https://arize.com/docs/ax/rest-reference/errors#invalid-request",
  "detail": "Unrecognized key: \"api_key\""
}
```


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.trigger_integration_test_request import TriggerIntegrationTestRequest
from arize._generated.api_client.models.trigger_integration_test_response import TriggerIntegrationTestResponse
from arize._generated.api_client.rest import ApiException
from pprint import pprint

# Defining the host is optional and defaults to https://api.arize.com
# See configuration.py for a list of all supported configuration parameters.
configuration = arize._generated.api_client.Configuration(
    host = "https://api.arize.com"
)

# The client must configure the authentication and authorization parameters
# in accordance with the API server security policy.
# Examples for each auth method are provided below, use the example that
# satisfies your auth use case.

# Configure Bearer authorization (<api-key>): bearerAuth
configuration = arize._generated.api_client.Configuration(
    access_token = os.environ["BEARER_TOKEN"]
)

# Enter a context with an instance of the API client
with arize._generated.api_client.ApiClient(configuration) as api_client:
    # Create an instance of the API class
    api_instance = arize._generated.api_client.IntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique integration identifier.
    trigger_integration_test_request = {"space_id":"U3BhY2U6MTIzOmFiYw==","model":"gpt-4o"} # TriggerIntegrationTestRequest | Body containing the space and model to test the integration with

    try:
        # Test an integration
        api_response = api_instance.test_integration(integration_id, trigger_integration_test_request)
        print("The response of IntegrationsApi->test_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling IntegrationsApi->test_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique integration identifier. | 
 **trigger_integration_test_request** | [**TriggerIntegrationTestRequest**](TriggerIntegrationTestRequest.md)| Body containing the space and model to test the integration with | 

### Return type

[**TriggerIntegrationTestResponse**](TriggerIntegrationTestResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | The outcome of the test request |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | The supplied model failed validation. |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_integration**
> Integration update_integration(integration_id, update_integration_request)

Update an integration

Partially update an integration. `type` is immutable (and, for `LLM`,
`config.provider`). At least one updatable field must be provided.

**Payload Requirements**
- `type` is required and must match the stored integration's type.
  A mismatch between `LLM` and either `AGENT` or `EVALUATOR` returns
  `422`. A mismatch between `AGENT` and `EVALUATOR` returns `404`.
- At least one updatable field (`name`, `description`, `scopings`, `config`)
  must be provided in addition to `type`.
- For `type: LLM`, an empty `config` or one with only `provider` does not
  count as an update. Supply a mutable config field, `name`, or `scopings`.
  A patch without any such field returns `422`.
- For `type: LLM`, a `config.auth` block with `auth_type: DEFAULT`
  must match the CUSTOM or AWS_BEDROCK shape. Mixing the two credential
  shapes, or omitting the role when supplying Bedrock fields, returns
  `400`. A block with only `auth_type: DEFAULT` follows the stored
  provider's requirements. A well-formed block identifying another
  provider returns `422`.
- Scalar fields deep-merge: omit = keep, explicit `null` = clear (for
  nullable fields).
- Collection fields (`scopings`, `config.headers`) replace the existing
  values when provided.
- For `type: EVALUATOR`, `config.headers` accepts a string map (replace),
  `null` (clear), or may be omitted (keep). If you change the endpoint of
  an integration with stored headers, provide replacement headers or
  explicitly clear them.
- `type: EVALUATOR` requires the remote evaluators feature to be enabled.

**Valid example** (`type: EVALUATOR`)
```json
{
  "type": "EVALUATOR",
  "config": {
    "endpoint": "https://eval.example.com/v2/evaluate",
    "headers": { "Authorization": "Bearer <token-for-new-endpoint>" }
  }
}
```

**Invalid example** (no updatable field)
```json
{
  "type": "LLM",
  "config": { "provider": "OPEN_AI" }
}
```
Example `422` response (the `detail` text can vary)
```json
{
  "status": 422,
  "title": "Unprocessable Entity",
  "type": "https://arize.com/docs/ax/rest-reference/errors#validation-error",
  "detail": "At least one updatable field (name, scopings, or a mutable config field) must be provided"
}
```


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.integration import Integration
from arize._generated.api_client.models.update_integration_request import UpdateIntegrationRequest
from arize._generated.api_client.rest import ApiException
from pprint import pprint

# Defining the host is optional and defaults to https://api.arize.com
# See configuration.py for a list of all supported configuration parameters.
configuration = arize._generated.api_client.Configuration(
    host = "https://api.arize.com"
)

# The client must configure the authentication and authorization parameters
# in accordance with the API server security policy.
# Examples for each auth method are provided below, use the example that
# satisfies your auth use case.

# Configure Bearer authorization (<api-key>): bearerAuth
configuration = arize._generated.api_client.Configuration(
    access_token = os.environ["BEARER_TOKEN"]
)

# Enter a context with an instance of the API client
with arize._generated.api_client.ApiClient(configuration) as api_client:
    # Create an instance of the API class
    api_instance = arize._generated.api_client.IntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique integration identifier.
    update_integration_request = {"type":"LLM","name":"Updated OpenAI","config":{"is_function_calling_enabled":true}} # UpdateIntegrationRequest | Partially update an integration. The body is discriminated by `type`. Omitted fields are left unchanged.  **Payload Requirements** - `type` is required and must match the stored integration's type.   A mismatch between `LLM` and either `AGENT` or `EVALUATOR` returns   `422`. A mismatch between `AGENT` and `EVALUATOR` returns `404`. - At least one updatable field (`name`, `scopings`, `config`, or — for   `AGENT` and `EVALUATOR` — `description`) must be provided in addition   to `type`. `description` is not a valid field for `type: LLM` and is   rejected. - For `LLM`, `config.provider` is immutable, and config-field   applicability is provider-specific (enforced with 422) — see the   per-field docs on `UpdateLlmConfig`. - Envelope and `config` scalar fields deep-merge: omit = keep, explicit   `null` = clear (for nullable fields). - Collections (`scopings`, `config.model_names`, `config.headers`,   `config.request_presets`) replace the existing values when provided. - For `type: EVALUATOR`, `config.headers` accepts a string map (replace),   `null` (clear), or may be omitted (keep). To change an endpoint with   stored headers, supply replacement headers or explicitly clear them.  **Valid example** ```json {   \"type\": \"LLM\",   \"name\": \"Updated OpenAI\",   \"config\": { \"is_function_calling_enabled\": true } } ```  **Invalid example** (empty body) ```json {} ``` Example `400` response (the `detail` text can vary) ```json {   \"status\": 400,   \"title\": \"Bad Request\",   \"type\": \"https://arize.com/docs/ax/rest-reference/errors#invalid-request\",   \"detail\": \"type: Invalid discriminator value. Expected 'LLM' | 'AGENT' | 'EVALUATOR'\" } ``` 

    try:
        # Update an integration
        api_response = api_instance.update_integration(integration_id, update_integration_request)
        print("The response of IntegrationsApi->update_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling IntegrationsApi->update_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique integration identifier. | 
 **update_integration_request** | [**UpdateIntegrationRequest**](UpdateIntegrationRequest.md)| Partially update an integration. The body is discriminated by &#x60;type&#x60;. Omitted fields are left unchanged.  **Payload Requirements** - &#x60;type&#x60; is required and must match the stored integration&#39;s type.   A mismatch between &#x60;LLM&#x60; and either &#x60;AGENT&#x60; or &#x60;EVALUATOR&#x60; returns   &#x60;422&#x60;. A mismatch between &#x60;AGENT&#x60; and &#x60;EVALUATOR&#x60; returns &#x60;404&#x60;. - At least one updatable field (&#x60;name&#x60;, &#x60;scopings&#x60;, &#x60;config&#x60;, or — for   &#x60;AGENT&#x60; and &#x60;EVALUATOR&#x60; — &#x60;description&#x60;) must be provided in addition   to &#x60;type&#x60;. &#x60;description&#x60; is not a valid field for &#x60;type: LLM&#x60; and is   rejected. - For &#x60;LLM&#x60;, &#x60;config.provider&#x60; is immutable, and config-field   applicability is provider-specific (enforced with 422) — see the   per-field docs on &#x60;UpdateLlmConfig&#x60;. - Envelope and &#x60;config&#x60; scalar fields deep-merge: omit &#x3D; keep, explicit   &#x60;null&#x60; &#x3D; clear (for nullable fields). - Collections (&#x60;scopings&#x60;, &#x60;config.model_names&#x60;, &#x60;config.headers&#x60;,   &#x60;config.request_presets&#x60;) replace the existing values when provided. - For &#x60;type: EVALUATOR&#x60;, &#x60;config.headers&#x60; accepts a string map (replace),   &#x60;null&#x60; (clear), or may be omitted (keep). To change an endpoint with   stored headers, supply replacement headers or explicitly clear them.  **Valid example** &#x60;&#x60;&#x60;json {   \&quot;type\&quot;: \&quot;LLM\&quot;,   \&quot;name\&quot;: \&quot;Updated OpenAI\&quot;,   \&quot;config\&quot;: { \&quot;is_function_calling_enabled\&quot;: true } } &#x60;&#x60;&#x60;  **Invalid example** (empty body) &#x60;&#x60;&#x60;json {} &#x60;&#x60;&#x60; Example &#x60;400&#x60; response (the &#x60;detail&#x60; text can vary) &#x60;&#x60;&#x60;json {   \&quot;status\&quot;: 400,   \&quot;title\&quot;: \&quot;Bad Request\&quot;,   \&quot;type\&quot;: \&quot;https://arize.com/docs/ax/rest-reference/errors#invalid-request\&quot;,   \&quot;detail\&quot;: \&quot;type: Invalid discriminator value. Expected &#39;LLM&#39; | &#39;AGENT&#39; | &#39;EVALUATOR&#39;\&quot; } &#x60;&#x60;&#x60;  | 

### Return type

[**Integration**](Integration.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An integration object. |  -  |
**400** | Invalid request. When uploaded client certificate material is rejected, &#x60;code&#x60; says why. |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | The requested integration update failed validation. |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

