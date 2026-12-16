# arize._generated.api_client.RoleBindingsApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**create_role_binding**](RoleBindingsApi.md#create_role_binding) | **POST** /v2/role-bindings | Create a role binding
[**delete_role_binding**](RoleBindingsApi.md#delete_role_binding) | **DELETE** /v2/role-bindings/{binding_id} | Delete a role binding
[**get_role_binding**](RoleBindingsApi.md#get_role_binding) | **GET** /v2/role-bindings/{binding_id} | Get a role binding
[**list_role_bindings**](RoleBindingsApi.md#list_role_bindings) | **GET** /v2/role-bindings | List role bindings
[**update_role_binding**](RoleBindingsApi.md#update_role_binding) | **PATCH** /v2/role-bindings/{binding_id} | Update a role binding


# **create_role_binding**
> RoleBinding create_role_binding(create_role_binding_request)

Create a role binding

Create a new role binding that assigns a role to a user on a resource.
Binding a custom role requires a plan that includes custom roles.

**Payload Requirements**
- `role_id`, `user_id`, `resource_type`, and `resource_id` are required.
- `resource_type` must be `SPACE`, `PROJECT`, `PROMPT`, or `DATASET`.
- `resource_id` must be the global ID for the selected `resource_type`.
  For `PROMPT`, use the prompt's `id` returned by `GET /v2/prompts`.
  For `DATASET`, use the dataset's `id` returned by `GET /v2/datasets`.
- `user_id` is the ID of the user to bind the role to. For a **service
  key**, this is the ID of the key's bot user — not the ID of the person
  who created the key. Read it from `bot_user.id` on the
  `POST /v2/api-keys` response, or from `bot_user.id` on the matching
  service key entry returned by `GET /v2/api-keys`.
- Only one binding per user and resource is allowed. If the target user
  already has any binding on the resource, the request returns
  `409 Conflict`.
- System-managed fields (`id`, `created_at`, `updated_at`) are returned
  by the server and are rejected on input.

**Valid example**
```json
{
  "role_id": "Um9sZToxOlY0S2E=",
  "user_id": "VXNlcjoxOmxQZzI=",
  "resource_type": "PROJECT",
  "resource_id": "TW9kZWw6MTpGdmxM"
}
```

**Valid example — binding a role on a dataset**
```json
{
  "role_id": "Um9sZToxOlY0S2E=",
  "user_id": "VXNlcjoxOmxQZzI=",
  "resource_type": "DATASET",
  "resource_id": "RGF0YXNldDo1NjpxUndY"
}
```

**Valid example — binding a service key's bot user**
```json
{
  "role_id": "Um9sZToxOlY0S2E=",
  "user_id": "VXNlcjo0MzpiT3RV",
  "resource_type": "PROJECT",
  "resource_id": "TW9kZWw6MTpGdmxM"
}
```
`user_id` here is the bot user's ID from the service key's creation
response, not the caller's own ID.

**Invalid example**
```json
{
  "role_id": "Um9sZToxOlY0S2E=",
  "user_id": "VXNlcjoxOmxQZzI=",
  "resource_type": "PROJECT",
  "resource_id": "U3BhY2U6MTp1Rk4x"
}
```
This fails because `resource_id` must encode a `PROJECT` ID when
`resource_type` is `PROJECT`.

**Authorization**
For spaces, projects, and datasets, requires `ROLE_BINDING_CREATE` permission
on the resource. For prompts, requires both `ROLE_BINDING_CREATE` and
`ROLE_BINDING_DELETE` on the prompt. Prompt role assignments are
subject to the account plan.

Returns `403` if authorization fails, including when the resource does
not exist or belongs to another account. Returns `403` if the account
plan does not allow the prompt role assignment. Returns `404` if the
target user or role does not exist or belongs to another account.

Use `PATCH /v2/role-bindings/{binding_id}` to change the assigned role
for an existing binding.

### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_role_binding_request import CreateRoleBindingRequest
from arize._generated.api_client.models.role_binding import RoleBinding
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
    api_instance = arize._generated.api_client.RoleBindingsApi(api_client)
    create_role_binding_request = {"role_id":"Um9sZToxOmFCY0Q=","user_id":"VXNlcjo0MjphQmNE","resource_type":"SPACE","resource_id":"U3BhY2U6MTpWNEth"} # CreateRoleBindingRequest | Body containing role binding creation parameters.

    try:
        # Create a role binding
        api_response = api_instance.create_role_binding(create_role_binding_request)
        print("The response of RoleBindingsApi->create_role_binding:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling RoleBindingsApi->create_role_binding: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_role_binding_request** | [**CreateRoleBindingRequest**](CreateRoleBindingRequest.md)| Body containing role binding creation parameters. | 

### Return type

[**RoleBinding**](RoleBinding.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | A role binding object. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions, the account&#39;s plan doesn&#39;t include this capability, or the account has reached its plan&#39;s limit |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_role_binding**
> delete_role_binding(binding_id)

Delete a role binding

Delete a role binding by its ID.

**Authorization**
For spaces, projects, and datasets, requires `ROLE_BINDING_DELETE` permission
on the binding's resource. For prompts, requires both
`ROLE_BINDING_CREATE` and `ROLE_BINDING_DELETE` on the prompt.
If the binding does not exist, belongs to another account, or the caller
lacks the required permissions, the endpoint returns `404`.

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
    api_instance = arize._generated.api_client.RoleBindingsApi(api_client)
    binding_id = 'Um9sZUJpbmRpbmc6MTphQmNE' # str | The unique role binding identifier (base64)

    try:
        # Delete a role binding
        api_instance.delete_role_binding(binding_id)
    except Exception as e:
        print("Exception when calling RoleBindingsApi->delete_role_binding: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **binding_id** | **str**| The unique role binding identifier (base64) | 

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
**204** | Role binding successfully deleted. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_role_binding**
> RoleBinding get_role_binding(binding_id)

Get a role binding

Get a single role binding by its ID.

**Authorization**
Requires `ROLE_BINDING_READ` permission on the binding's resource. If
the binding does not exist, belongs to another account, or the caller
lacks this permission, the endpoint returns `404`.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.role_binding import RoleBinding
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
    api_instance = arize._generated.api_client.RoleBindingsApi(api_client)
    binding_id = 'Um9sZUJpbmRpbmc6MTphQmNE' # str | The unique role binding identifier (base64)

    try:
        # Get a role binding
        api_response = api_instance.get_role_binding(binding_id)
        print("The response of RoleBindingsApi->get_role_binding:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling RoleBindingsApi->get_role_binding: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **binding_id** | **str**| The unique role binding identifier (base64) | 

### Return type

[**RoleBinding**](RoleBinding.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | A role binding object. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_role_bindings**
> ListRoleBindingsResponse list_role_bindings(resource_type, limit=limit, cursor=cursor, user_id=user_id)

List role bindings

List role bindings for the authenticated user's account, filtered by
resource type. Results are paginated; use `limit` and `cursor` for
subsequent pages. A page may contain fewer results than `limit`, including
no results, even when `has_more` is true; continue with `next_cursor`
until `has_more` is false.

The `resource_type` query parameter is **required** and must be
`SPACE`, `PROJECT`, `PROMPT`, or `DATASET`. Use `user_id` to narrow the results to
a specific user, including a service key's bot user. The bot user's ID
is returned as `bot_user.id` from `POST /v2/api-keys` or `GET /v2/api-keys`.

**Authorization**
For `SPACE` and `PROJECT`, results are limited to spaces where the
caller has `ROLE_BINDING_READ`. For restricted projects, the caller
must also have `ROLE_BINDING_READ` on the project. For `PROMPT` and
`DATASET`, results are limited to resources where the caller has
`ROLE_BINDING_READ`, including through a direct role binding. If the
caller has no authorized resources, the endpoint returns `200` with an
empty list.

Returns `404` if `user_id` is supplied and does not correspond to a
user in the account.

### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_role_bindings_response import ListRoleBindingsResponse
from arize._generated.api_client.models.role_binding_resource_type import RoleBindingResourceType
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
    api_instance = arize._generated.api_client.RoleBindingsApi(api_client)
    resource_type = arize._generated.api_client.RoleBindingResourceType() # RoleBindingResourceType | Filter role bindings by resource type. - `SPACE` — Return only space-level bindings. - `PROJECT` — Return only project-level bindings. - `PROMPT` — Return only prompt-level bindings.
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)
    user_id = 'VXNlcjoxOmxQZzI=' # str | Filter role bindings by user. When provided, only bindings assigned to this user are returned. Must be a valid global user ID.  For a service key, pass its bot user's ID (`bot_user.id` from `POST /v2/api-keys` or `GET /v2/api-keys`) to list that key's bindings.  (optional)

    try:
        # List role bindings
        api_response = api_instance.list_role_bindings(resource_type, limit=limit, cursor=cursor, user_id=user_id)
        print("The response of RoleBindingsApi->list_role_bindings:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling RoleBindingsApi->list_role_bindings: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **resource_type** | [**RoleBindingResourceType**](.md)| Filter role bindings by resource type. - &#x60;SPACE&#x60; — Return only space-level bindings. - &#x60;PROJECT&#x60; — Return only project-level bindings. - &#x60;PROMPT&#x60; — Return only prompt-level bindings. | 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 
 **user_id** | **str**| Filter role bindings by user. When provided, only bindings assigned to this user are returned. Must be a valid global user ID.  For a service key, pass its bot user&#39;s ID (&#x60;bot_user.id&#x60; from &#x60;POST /v2/api-keys&#x60; or &#x60;GET /v2/api-keys&#x60;) to list that key&#39;s bindings.  | [optional] 

### Return type

[**ListRoleBindingsResponse**](ListRoleBindingsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of role binding objects. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_role_binding**
> RoleBinding update_role_binding(binding_id, update_role_binding_request)

Update a role binding

Update an existing role binding by changing its assigned role.
Assigning a custom role requires a plan that includes custom roles.

**Payload Requirements**
- `role_id` is required and replaces the currently assigned role.
- Only `role_id` is mutable. The binding identity, principal, resource,
  and timestamps stay the same.
- System-managed fields (`id`, `user_id`, `resource_type`,
  `resource_id`, `created_at`, `updated_at`) are not accepted in the
  request body.

**Valid example**
```json
{
  "role_id": "Um9sZToyOmRLMjQ="
}
```

**Invalid example**
```json
{
  "role_id": "Um9sZToyOmRLMjQ=",
  "user_id": "VXNlcjoxOmxQZzI="
}
```
This fails because only `role_id` can be updated on an existing binding.

**Authorization**
Requires both `ROLE_BINDING_CREATE` and `ROLE_BINDING_DELETE` permissions
on the binding's resource. Together, these permissions grant
administrator-level authority on the resource. If the binding does not
exist, belongs to another account, or the caller lacks either permission,
the endpoint returns `404`. Prompt role assignments are subject to
the account plan. If the plan does not allow the assignment, the
endpoint returns `403`.

### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.role_binding import RoleBinding
from arize._generated.api_client.models.update_role_binding_request import UpdateRoleBindingRequest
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
    api_instance = arize._generated.api_client.RoleBindingsApi(api_client)
    binding_id = 'Um9sZUJpbmRpbmc6MTphQmNE' # str | The unique role binding identifier (base64)
    update_role_binding_request = {"role_id":"Um9sZToyOmFCY0Q="} # UpdateRoleBindingRequest | Body containing role binding update parameters.

    try:
        # Update a role binding
        api_response = api_instance.update_role_binding(binding_id, update_role_binding_request)
        print("The response of RoleBindingsApi->update_role_binding:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling RoleBindingsApi->update_role_binding: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **binding_id** | **str**| The unique role binding identifier (base64) | 
 **update_role_binding_request** | [**UpdateRoleBindingRequest**](UpdateRoleBindingRequest.md)| Body containing role binding update parameters. | 

### Return type

[**RoleBinding**](RoleBinding.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | A role binding object. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions, the account&#39;s plan doesn&#39;t include this capability, or the account has reached its plan&#39;s limit |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

