# arize._generated.api_client.AIIntegrationsApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**create_ai_integration**](AIIntegrationsApi.md#create_ai_integration) | **POST** /v2/ai-integrations | Create an AI integration
[**delete_ai_integration**](AIIntegrationsApi.md#delete_ai_integration) | **DELETE** /v2/ai-integrations/{integration_id} | Delete an AI integration
[**get_ai_integration**](AIIntegrationsApi.md#get_ai_integration) | **GET** /v2/ai-integrations/{integration_id} | Get an AI integration
[**list_ai_integrations**](AIIntegrationsApi.md#list_ai_integrations) | **GET** /v2/ai-integrations | List AI integrations
[**update_ai_integration**](AIIntegrationsApi.md#update_ai_integration) | **PATCH** /v2/ai-integrations/{integration_id} | Update an AI integration


# **create_ai_integration**
> AiIntegration create_ai_integration(create_ai_integration_request)

Create an AI integration

<Warning>This endpoint is deprecated and will be removed. Use `POST /v2/integrations` with `type: LLM` to migrate.</Warning>

Create a new AI integration for an external LLM provider.

**Payload Requirements**
- `name` and `provider` are required.
- The integration name must be unique within the account.
- `provider` must be one of: `OPEN_AI`, `AZURE_OPEN_AI`, `AWS_BEDROCK`, `VERTEX_AI`, `ANTHROPIC`, `NVIDIA_NIM`, `GEMINI`, `CUSTOM`, `LITELLM`, `FIREWORKS`, `TOGETHER_AI`, `DEEP_SEEK`, `TYPE_SAFE_AI`, `PERPLEXITY`, `CLOUDFLARE`.
- If `scopings` is omitted, the integration defaults to account-wide visibility.
- `enable_default_models` defaults to `false` if not provided.
- `function_calling_enabled` defaults to `true` if not provided.
- `auth_type` defaults to `DEFAULT` if not provided.
- For `AWS_BEDROCK` provider, `provider_metadata` must include `role_arn`.
- For `VERTEX_AI` provider, `provider_metadata` must include `project_id`, `location`, and `project_access_label`.
- `TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` integrations are used only by Decision Judge evaluators. They require `api_key`. A `base_url`, a non-empty `model_names` or `headers`, `enable_default_models: true`, `function_calling_enabled: true`, or an `auth_type` other than `DEFAULT` returns `422`. Creating one returns `400` when this deployment has not enabled the provider. That is a deployment setting, separate from the account's Decision Judge access that the evaluator and task endpoints report as `403`.
- For `CLOUDFLARE` provider, `provider_metadata` must be `{"kind": "CLOUDFLARE", "account_id": "<32-character account ID>"}`.

**Valid example**
```json
{
  "name": "Production OpenAI",
  "provider": "OPEN_AI",
  "api_key": "sk-abc123...",
  "model_names": ["gpt-4", "gpt-4o"],
  "enable_default_models": true
}
```

**Invalid example** (missing required `provider`)
```json
{
  "name": "My Integration"
}
```

<Warning>This endpoint is in alpha, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Warning>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.ai_integration import AiIntegration
from arize._generated.api_client.models.create_ai_integration_request import CreateAiIntegrationRequest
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
    api_instance = arize._generated.api_client.AIIntegrationsApi(api_client)
    create_ai_integration_request = {"name":"Production OpenAI","provider":"OPEN_AI","api_key":"sk-abc123...","model_names":["gpt-4","gpt-4o"],"enable_default_models":true,"scopings":[{"organization_id":"QWNjb3VudE9yZzoxMjM6YWJj","space_id":null}]} # CreateAiIntegrationRequest | Body containing AI integration creation parameters

    try:
        # Create an AI integration
        api_response = api_instance.create_ai_integration(create_ai_integration_request)
        print("The response of AIIntegrationsApi->create_ai_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AIIntegrationsApi->create_ai_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_ai_integration_request** | [**CreateAiIntegrationRequest**](CreateAiIntegrationRequest.md)| Body containing AI integration creation parameters | 

### Return type

[**AiIntegration**](AiIntegration.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | An AI integration object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_ai_integration**
> delete_ai_integration(integration_id)

Delete an AI integration

<Warning>This endpoint is deprecated and will be removed. Use `DELETE /v2/integrations/{integration_id}` to migrate.</Warning>

Delete an AI integration by its ID. This operation is irreversible.

<Warning>This endpoint is in alpha, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Warning>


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
    api_instance = arize._generated.api_client.AIIntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique AI integration identifier (base64)

    try:
        # Delete an AI integration
        api_instance.delete_ai_integration(integration_id)
    except Exception as e:
        print("Exception when calling AIIntegrationsApi->delete_ai_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique AI integration identifier (base64) | 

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
**204** | AI integration successfully deleted |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_ai_integration**
> AiIntegration get_ai_integration(integration_id)

Get an AI integration

<Warning>This endpoint is deprecated and will be removed. Use `GET /v2/integrations/{integration_id}` to migrate.</Warning>

Get a specific AI integration by its ID.

<Warning>This endpoint is in alpha, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Warning>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.ai_integration import AiIntegration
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
    api_instance = arize._generated.api_client.AIIntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique AI integration identifier (base64)

    try:
        # Get an AI integration
        api_response = api_instance.get_ai_integration(integration_id)
        print("The response of AIIntegrationsApi->get_ai_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AIIntegrationsApi->get_ai_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique AI integration identifier (base64) | 

### Return type

[**AiIntegration**](AiIntegration.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An AI integration object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_ai_integrations**
> ListAiIntegrationsResponse list_ai_integrations(space_id=space_id, space_name=space_name, name=name, provider=provider, limit=limit, cursor=cursor)

List AI integrations

<Warning>This endpoint is deprecated and will be removed. Use `GET /v2/integrations?type=LLM` to migrate.</Warning>

List AI integrations the user has access to.

Use `provider` to return only integrations of one provider.
`TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` integrations are used only
by Decision Judge evaluators. They are returned only when `provider`
names them; a request without `provider` returns every other provider.

<Warning>This endpoint is in alpha, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Warning>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.ai_integration_provider import AiIntegrationProvider
from arize._generated.api_client.models.list_ai_integrations_response import ListAiIntegrationsResponse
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
    api_instance = arize._generated.api_client.AIIntegrationsApi(api_client)
    space_id = 'U3BhY2U6MTIzNDU=' # str | Filter search results to a particular space ID (optional)
    space_name = 'my-space' # str | Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  (optional)
    name = 'production' # str | Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, `name=prod` matches \"production\", \"my-prod-dataset\", etc. If omitted, no name filtering is applied and all resources are returned.  (optional)
    provider = arize._generated.api_client.AiIntegrationProvider() # AiIntegrationProvider | Return only AI integrations of this provider. When omitted, integrations of every provider except `TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` are returned. Those providers are used only by Decision Judge evaluators and are listed only when requested here. (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List AI integrations
        api_response = api_instance.list_ai_integrations(space_id=space_id, space_name=space_name, name=name, provider=provider, limit=limit, cursor=cursor)
        print("The response of AIIntegrationsApi->list_ai_integrations:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AIIntegrationsApi->list_ai_integrations: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **space_id** | **str**| Filter search results to a particular space ID | [optional] 
 **space_name** | **str**| Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  | [optional] 
 **name** | **str**| Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, &#x60;name&#x3D;prod&#x60; matches \&quot;production\&quot;, \&quot;my-prod-dataset\&quot;, etc. If omitted, no name filtering is applied and all resources are returned.  | [optional] 
 **provider** | [**AiIntegrationProvider**](.md)| Return only AI integrations of this provider. When omitted, integrations of every provider except &#x60;TYPE_SAFE_AI&#x60;, &#x60;PERPLEXITY&#x60;, and &#x60;CLOUDFLARE&#x60; are returned. Those providers are used only by Decision Judge evaluators and are listed only when requested here. | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListAiIntegrationsResponse**](ListAiIntegrationsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of AI integration objects |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_ai_integration**
> AiIntegration update_ai_integration(integration_id, update_ai_integration_request)

Update an AI integration

<Warning>This endpoint is deprecated and will be removed. Use `PATCH /v2/integrations/{integration_id}` with `type: LLM` to migrate.</Warning>

Update an AI integration's configuration. At least one field must be provided.
Omitted fields are left unchanged.

**Payload Requirements**
- At least one of the updatable fields must be provided.
- `name`, if provided, must be unique within the account.
- `api_key` can be set to `null` to remove the existing key, or omitted to keep it unchanged.
- To change `base_url`, re-enter or remove every stored API key, custom header value, and OAuth client secret. Otherwise, the request returns `422`.
- `scopings`, if provided, replaces all existing scoping rules.
- `provider_metadata`, if provided, replaces existing metadata. Set to `null` to remove.
- For `TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` integrations (used only by Decision Judge evaluators), the same fields as on create return `422`, and `api_key` cannot be set to `null`. The provider cannot be changed. For `CLOUDFLARE`, `provider_metadata` must be a `CLOUDFLARE` kind and cannot be removed.

**Valid example**
```json
{
  "name": "Updated Integration",
  "model_names": ["gpt-4o", "gpt-4o-mini"]
}
```

**Invalid example** (empty body)
```json
{}
```

<Warning>This endpoint is in alpha, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Warning>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.ai_integration import AiIntegration
from arize._generated.api_client.models.update_ai_integration_request import UpdateAiIntegrationRequest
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
    api_instance = arize._generated.api_client.AIIntegrationsApi(api_client)
    integration_id = 'TGxtSW50ZWdyYXRpb246MTI6YUJjRA==' # str | The unique AI integration identifier (base64)
    update_ai_integration_request = {"name":"Updated OpenAI Integration","api_key":null,"model_names":["gpt-4o","gpt-4o-mini"]} # UpdateAiIntegrationRequest | Body containing AI integration update parameters. At least one field must be provided.

    try:
        # Update an AI integration
        api_response = api_instance.update_ai_integration(integration_id, update_ai_integration_request)
        print("The response of AIIntegrationsApi->update_ai_integration:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AIIntegrationsApi->update_ai_integration: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **integration_id** | **str**| The unique AI integration identifier (base64) | 
 **update_ai_integration_request** | [**UpdateAiIntegrationRequest**](UpdateAiIntegrationRequest.md)| Body containing AI integration update parameters. At least one field must be provided. | 

### Return type

[**AiIntegration**](AiIntegration.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An AI integration object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

