# arize._generated.api_client.APIKeysApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**create_api_key**](APIKeysApi.md#create_api_key) | **POST** /v2/api-keys | Create an API key
[**list_api_keys**](APIKeysApi.md#list_api_keys) | **GET** /v2/api-keys | List API keys
[**refresh_api_key**](APIKeysApi.md#refresh_api_key) | **POST** /v2/api-keys/{api_key_id}/refresh | Refresh an API key
[**revoke_api_key**](APIKeysApi.md#revoke_api_key) | **PUT** /v2/api-keys/{api_key_id}/revoke | Revoke an API key


# **create_api_key**
> CreateApiKeyResponse create_api_key(create_api_key_request)

Create an API key

Create a new API key for the authenticated user.

- Choose `key_type: "USER"` for a personal key that authenticates as you, or
  `key_type: "SERVICE"` for an automated service account key. The field is required.
- For service keys, send `organizations` as an explicit array. Omitting it or sending
  `null` returns 422. Service keys with the ADMIN account role can send `[]` and inherit
  access to all organizations and spaces. Other service keys require at least one space
  assignment. Multiple organizations and multiple spaces per organization are supported.
- For `USER` keys, the key inherits the authenticated user's own permissions.
- You may only assign roles at or below your own privilege level. Attempting to
  assign a role higher than your own returns `422 Unprocessable Entity`.
- All roles default to minimum privilege when omitted: space roles default to `MEMBER`,
  organization roles default to `READ_ONLY`, and `account_role` defaults to `MEMBER`.

**Authorization:**
- **User keys:** The authenticated user may create personal keys for themselves.
- **Service keys:** The account's plan must include service keys. Creating one without
  organization or space assignments requires the Account Admin role. For explicit assignments,
  the caller needs `SERVICE_KEY_CREATE` in every target space.
  Assigning a custom role also requires a plan that includes custom roles.
  A plan-upgrade `403` names the missing entitlement in `entitlement`: `SERVICE_KEYS` or
  `CUSTOM_ROLES`.

When developer access is disabled for an account, users cannot create user keys or service
keys. Existing service keys remain active with their assigned roles.

**Account key lifetime limit:** Your account may limit the maximum lifetime of API keys.
The limit applies to both user keys and service keys. When it is set and `expires_at` is
omitted, the key expires at the maximum lifetime from now. An `expires_at` beyond the
maximum is rejected with `422 Unprocessable Entity`.

The full API key value (`key`) is **only returned once** in the creation response.
Store it securely — it cannot be retrieved again. Use the `redacted_key` field on
subsequent reads.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_api_key_request import CreateApiKeyRequest
from arize._generated.api_client.models.create_api_key_response import CreateApiKeyResponse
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
    api_instance = arize._generated.api_client.APIKeysApi(api_client)
    create_api_key_request = {"key_type":"USER","name":"My dev key"} # CreateApiKeyRequest | Body containing API key creation parameters

    try:
        # Create an API key
        api_response = api_instance.create_api_key(create_api_key_request)
        print("The response of APIKeysApi->create_api_key:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling APIKeysApi->create_api_key: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_api_key_request** | [**CreateApiKeyRequest**](CreateApiKeyRequest.md)| Body containing API key creation parameters | 

### Return type

[**CreateApiKeyResponse**](CreateApiKeyResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | API key successfully created or refreshed. The raw key is only returned once. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions, the account&#39;s plan doesn&#39;t include this capability, or the account has reached its plan&#39;s limit |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_api_keys**
> ListApiKeysResponse list_api_keys(key_type=key_type, status=status, space_id=space_id, user_id=user_id, limit=limit, cursor=cursor)

List API keys

List API keys. Returns metadata for each key (id, name, description,
key_type, status, redacted_key, created_at, expires_at, created_by_user_id). The raw key
secret is never returned after creation.

Results can be filtered by key type, status, space, and creator. Responses are
paginated; use `limit` and `cursor` and the response `pagination.next_cursor` for
subsequent pages.

**Service keys (`key_type=SERVICE`):** Provide `space_id` to return all service keys for
that space. When `key_type` is omitted alongside `space_id`, service keys are returned
implicitly. Requires the `SERVICE_KEY_READ` permission in the space (or account/space admin).
Optionally combine with `user_id` to filter service keys by their creator — available to any
caller with space access (not admin-gated). Each service key entry includes `bot_user`,
with the same fields as the bot user returned by `POST /v2/api-keys` — use `bot_user.id`
as the `user_id` when creating a role binding for the key. Unlike the create response,
`bot_user.organizations` may be empty in a list response:
- When `space_id` is set, `bot_user.organizations` is always empty, including for the
  queried space. The bot user may hold bindings in spaces or organizations the caller
  cannot read, so the space-scoped listing returns no bindings.
- When the bot user cannot be resolved (for example, it was deleted while the list ran),
  `bot_user.name` is empty, `bot_user.organizations` is empty, and `bot_user.account_role`
  is a `MEMBER` placeholder, not the bot user's real role. Do not make role decisions from
  `account_role` when `name` is empty.

**User keys (`key_type=USER`):** Returned by default (no `space_id`). Provide `user_id` to
view keys belonging to a specific user — account admins only; non-admins receive `403`.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.api_key_status import ApiKeyStatus
from arize._generated.api_client.models.api_key_type import ApiKeyType
from arize._generated.api_client.models.list_api_keys_response import ListApiKeysResponse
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
    api_instance = arize._generated.api_client.APIKeysApi(api_client)
    key_type = arize._generated.api_client.ApiKeyType() # ApiKeyType | Filter by API key type. - USER - Key associated with a specific user. - SERVICE - Key associated with a bot user for service authentication.  (optional)
    status = arize._generated.api_client.ApiKeyStatus() # ApiKeyStatus | Filter by API key status. - ACTIVE - Only return keys that are valid for use. - EXPIRED - Only return keys whose `expires_at` has passed and that were not revoked. - REVOKED - Only return keys that have been revoked.  When not specified, defaults to `ACTIVE`.  (optional)
    space_id = 'U3BhY2U6MTIzNDU=' # str | Filter search results to a particular space ID (optional)
    user_id = 'VXNlcjoxMjM0NQ==' # str | Filter results by user (base64 global user ID). When provided, only records associated with this user are returned. Access requirements vary by endpoint — some endpoints restrict this filter to account admins.  (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List API keys
        api_response = api_instance.list_api_keys(key_type=key_type, status=status, space_id=space_id, user_id=user_id, limit=limit, cursor=cursor)
        print("The response of APIKeysApi->list_api_keys:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling APIKeysApi->list_api_keys: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **key_type** | [**ApiKeyType**](.md)| Filter by API key type. - USER - Key associated with a specific user. - SERVICE - Key associated with a bot user for service authentication.  | [optional] 
 **status** | [**ApiKeyStatus**](.md)| Filter by API key status. - ACTIVE - Only return keys that are valid for use. - EXPIRED - Only return keys whose &#x60;expires_at&#x60; has passed and that were not revoked. - REVOKED - Only return keys that have been revoked.  When not specified, defaults to &#x60;ACTIVE&#x60;.  | [optional] 
 **space_id** | **str**| Filter search results to a particular space ID | [optional] 
 **user_id** | **str**| Filter results by user (base64 global user ID). When provided, only records associated with this user are returned. Access requirements vary by endpoint — some endpoints restrict this filter to account admins.  | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListApiKeysResponse**](ListApiKeysResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of API keys matching the request filters. The raw key secret is never returned. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **refresh_api_key**
> RefreshApiKeyResponse refresh_api_key(api_key_id, refresh_api_key_request=refresh_api_key_request)

Refresh an API key

Atomically revoke an existing API key and issue a replacement with the same
metadata (name, description, and key type).

The old key is invalidated and the new key is activated in a single transaction —
there is no window where neither key is valid. The full new key value (`key`) is
**only returned once** in the response. Store it securely.

When developer access is disabled for an account, refreshing a user key or service key
returns `403`.

**Authorization:**
- **User keys:** The creator or an account admin may refresh the key.
- **Service keys:** Only account admins can refresh keys with the Account Admin role or keys
  without space bindings. For other service keys, account admins and admins of every bound
  space can refresh the key regardless of who created it. Other callers must have
  `SERVICE_KEY_CREATE` in every bound space and must be the key's creator.

**Expiry behaviour:** `expires_at` is **required** when the existing key has an expiry
— omitting it would extend the key's lifetime to unbounded and is rejected with `422`.
For unbounded existing keys, `expires_at` may be omitted (the replacement is also
unbounded) or supplied to add a specific expiry. The value must not be later than the
existing key's expiry; to issue a key with a longer lifetime, use `POST /v2/api-keys`.

**Account key lifetime limit:** If your account limits the maximum API key lifetime, an
`expires_at` beyond that maximum is rejected with `422`. When the existing key has no
expiry and `expires_at` is omitted, the refreshed key expires at the maximum lifetime from
now. To bring a key that exceeds the limit into compliance, supply a compliant `expires_at`.

**Grace period:** Supply `grace_period_seconds` in the request body to keep the old key
valid after the refresh until the earlier of its existing `expires_at` and the end of the
grace window. The old key reports `ACTIVE` until then and `EXPIRED` after. If
`grace_period_seconds` is omitted or `0`, the old key is revoked immediately.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.refresh_api_key_request import RefreshApiKeyRequest
from arize._generated.api_client.models.refresh_api_key_response import RefreshApiKeyResponse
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
    api_instance = arize._generated.api_client.APIKeysApi(api_client)
    api_key_id = 'QXBpS2V5OjEyMzQ1' # str | The unique API key identifier (base64)
    refresh_api_key_request = {} # RefreshApiKeyRequest | Optional body for tightening expiry on the new key and/or setting a grace period on the old key. Refresh cannot extend a key's lifetime: with an empty body the refreshed key inherits the old key's expiry, and an explicit `expires_at` later than the old key's expiry is rejected with 422.  (optional)

    try:
        # Refresh an API key
        api_response = api_instance.refresh_api_key(api_key_id, refresh_api_key_request=refresh_api_key_request)
        print("The response of APIKeysApi->refresh_api_key:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling APIKeysApi->refresh_api_key: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **api_key_id** | **str**| The unique API key identifier (base64) | 
 **refresh_api_key_request** | [**RefreshApiKeyRequest**](RefreshApiKeyRequest.md)| Optional body for tightening expiry on the new key and/or setting a grace period on the old key. Refresh cannot extend a key&#39;s lifetime: with an empty body the refreshed key inherits the old key&#39;s expiry, and an explicit &#x60;expires_at&#x60; later than the old key&#39;s expiry is rejected with 422.  | [optional] 

### Return type

[**RefreshApiKeyResponse**](RefreshApiKeyResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Refreshed API key. The raw replacement key is only returned once. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **revoke_api_key**
> revoke_api_key(api_key_id)

Revoke an API key

Revoke an API key by its ID. The key will immediately stop working for authentication. Revoking an
already-revoked key is a no-op and still returns `204`.

**Authorization:**
- **User keys:** The key's creator or an account admin may revoke the key.
- **Service keys:** Only account admins can revoke keys with the Account Admin role or keys
  without space bindings. For other service keys, account admins and admins of every bound
  space can revoke the key regardless of who created it. Other callers must have
  `SERVICE_KEY_REVOKE` in every bound space and must be the key's creator.
  Callers without read access to the key receive `404` to prevent key-ID enumeration.

  <Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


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
    api_instance = arize._generated.api_client.APIKeysApi(api_client)
    api_key_id = 'QXBpS2V5OjEyMzQ1' # str | The unique API key identifier (base64)

    try:
        # Revoke an API key
        api_instance.revoke_api_key(api_key_id)
    except Exception as e:
        print("Exception when calling APIKeysApi->revoke_api_key: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **api_key_id** | **str**| The unique API key identifier (base64) | 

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
**204** | API key successfully revoked |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

