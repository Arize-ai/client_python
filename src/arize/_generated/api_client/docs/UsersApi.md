# arize._generated.api_client.UsersApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**create_user**](UsersApi.md#create_user) | **POST** /v2/users | Create a user
[**delete_user**](UsersApi.md#delete_user) | **DELETE** /v2/users/{user_id} | Delete a user
[**get_user**](UsersApi.md#get_user) | **GET** /v2/users/{user_id} | Get a user
[**list_users**](UsersApi.md#list_users) | **GET** /v2/users | List users
[**resend_user_invitation**](UsersApi.md#resend_user_invitation) | **POST** /v2/users/{user_id}/resend-invitation | Resend a user invitation
[**reset_user_password**](UsersApi.md#reset_user_password) | **POST** /v2/users/{user_id}/reset-password | Trigger a password-reset email for a user
[**update_user**](UsersApi.md#update_user) | **PATCH** /v2/users/{user_id} | Update a user


# **create_user**
> User create_user(create_user_request)

Create a user

Create a new account user with explicit invite control.

**Invite modes**
- `NONE` — add the user directly with no invitation (for SSO-only accounts). The user
  is immediately active and can log in via the configured identity provider.
- `EMAIL_LINK` — create an `INVITED` invitation and send the user an email with a
  link to complete the invitation flow. The response
  has `INVITED` status, an opaque invitation ID, and the email address as its name.
  This response does not identify whether the recipient has another account.
- `TEMPORARY_PASSWORD` — provision a user with a temporary password. The response
  returns the password once and reports `EXPIRED` for the unverified user. The
  user must reset the password on first login.

Arize SaaS screens the normalized email domain for direct provisioning and new
or replacement invitations. A disposable domain returns 422. If the check is
unavailable, the request proceeds. Reusing a valid invitation skips the check.

**Idempotency on `email`**

For `EMAIL_LINK`, an identical pending invitation with a valid link returns
`200 OK` after another email delivery attempt succeeds. A retry keeps the saved
invitation and its valid link. If delivery fails, the request returns a service
error and can be retried. Revoke a pending invitation before changing its requested access.
An expired invitation can be replaced with a new link (`201 Created`).
New requests return `201 Created` regardless of the recipient’s account status.
Responses do not reveal the recipient’s account or move eligibility.

For `TEMPORARY_PASSWORD`:

| Existing state | Behavior | Response |
| --- | --- | --- |
| New recipient with no live email invitation | Provision a user with a temporary password | `201 Created` |
| Live email invitation | Revoke the invitation before provisioning with a temporary password | `409 Conflict` |
| `ACTIVE` | Email belongs to an existing member | `409 Conflict` |
| Expired email invitation or eligible unverified user | Provision or re-provision the user with a temporary password | `201 Created` |
| `inactive` | User has been deactivated and cannot be re-invited | `409 Conflict` |

Callers without permission to read users receive a generic `400 Bad Request`
for these existing-user and live-invitation conflicts.

When `invite_mode` is `NONE` and the email already belongs to an active account member,
the request returns `409 Conflict`.

If email delivery fails after the invitation is saved, repeat the identical
creation request or find the invitation in the users list and call its resend
endpoint. Both paths attempt delivery again. Concurrent identical creation
requests can send more than one email with the same valid link. A pending
invitation with different requested access must be revoked before replacement.

**Payload requirements**
- `name` — required, 1–255 characters
- `email` — required, must be a valid email address; used as the idempotency key
- `role` — required. `PREDEFINED` roles are `ADMIN`, `MEMBER`, `MEMBER_UI_ONLY`, or `ANNOTATOR`; sets the account-level role. `CUSTOM` is reserved and returns 422.
- `invite_mode` — required, one of `NONE`, `EMAIL_LINK`, `TEMPORARY_PASSWORD`

For accounts that require SAML, new recipients receive a SAML sign-in link.
Existing recipients follow the account-move flow and must satisfy the destination
account's SAML requirements. Invitation links do not bypass SAML authentication.
For `EMAIL_LINK`, the supplied name does not replace the recipient's profile name.

Some email domains cannot be provisioned directly in an account. These requests
return `400`; use `EMAIL_LINK` so the recipient can accept from their own mailbox.
If the email domain cannot be checked because of a temporary service issue, the
request returns `503` and can be retried.
While invitations are paused, all invite modes return `403`.

Requires account admin, member, or `MEMBER_UI_ONLY` role. Account role ceilings apply. Admins
can assign any supported predefined role. Members can assign `MEMBER`, `MEMBER_UI_ONLY`, or
`ANNOTATOR`. `MEMBER_UI_ONLY` users can assign `MEMBER_UI_ONLY` or `ANNOTATOR`. Annotators
cannot invite users. Account-level `USER_CREATE` permission does not bypass these role limits.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>

### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_user_request import CreateUserRequest
from arize._generated.api_client.models.user import User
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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    create_user_request = {"name":"Jane Smith","email":"jane.smith@example.com","role":{"type":"PREDEFINED","name":"MEMBER"},"invite_mode":"EMAIL_LINK"} # CreateUserRequest | Body containing user creation parameters and invite control.

    try:
        # Create a user
        api_response = api_instance.create_user(create_user_request)
        print("The response of UsersApi->create_user:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling UsersApi->create_user: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_user_request** | [**CreateUserRequest**](CreateUserRequest.md)| Body containing user creation parameters and invite control. | 

### Return type

[**User**](User.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An account user object |  -  |
**201** | User created successfully |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |
**503** | Service temporarily unavailable |  -  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_user**
> delete_user(user_id)

Delete a user

Delete (deactivate) a user from the caller's account. `user_id` accepts either a user ID
or an invitation ID. An invitation ID identifies a pending invitation. Deleting it revokes the
invitation and deactivates any linked unverified user in the caller's account.

The user's status becomes `inactive`, preventing login. The operation revokes pending
invitations, organization memberships, space memberships, developer API keys, and non-account
role bindings. The account-level role binding remains. After commit, REST user API keys are
revoked on a best-effort basis. A key revocation service failure does not undo deactivation
or change the 204 response.

Inactive users cannot be re-invited through the create endpoint. Callers cannot delete
themselves. Repeating delete for an inactive user returns 204.

Requires account admin role or USER_DELETE permission. Deleting another account admin requires the
caller to have the account admin role. Other callers with USER_DELETE permission receive 403.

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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    user_id = 'VXNlcjoxMjM0NQ==' # str | The unique user identifier (base64)

    try:
        # Delete a user
        api_instance.delete_user(user_id)
    except Exception as e:
        print("Exception when calling UsersApi->delete_user: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **user_id** | **str**| The unique user identifier (base64) | 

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
**204** | User successfully removed from the account |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_user**
> User get_user(user_id)

Get a user

Get a specific user by their ID.

Requires account admin role, account member role, or USER_READ permission at the account level.

Returns 404 if the user does not exist, does not belong to the caller's account, or the caller lacks read permission.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.user import User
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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    user_id = 'VXNlcjoxMjM0NQ==' # str | The unique user identifier (base64)

    try:
        # Get a user
        api_response = api_instance.get_user(user_id)
        print("The response of UsersApi->get_user:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling UsersApi->get_user: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **user_id** | **str**| The unique user identifier (base64) | 

### Return type

[**User**](User.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An account user object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_users**
> ListUsersResponse list_users(limit=limit, cursor=cursor, email=email, status=status)

List users

List users in the account with cursor-based pagination. Results are sorted by
creation date ascending (oldest first). The list includes members and pending
invitations, including invitations whose links have expired.

When filtering by status, including `ACTIVE`, a page can contain fewer than
`limit` users or be empty while `has_more` is true. Continue with
`next_cursor` until `has_more` is false.

Requires account admin role, account member role, or USER_READ permission at the
account level.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_users_response import ListUsersResponse
from arize._generated.api_client.models.user_status import UserStatus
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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)
    email = 'jane@example.com' # str | Filter users by email address (case-insensitive partial match, up to 255 characters). Results are scoped to users visible to the caller.  (optional)
    status = [arize._generated.api_client.UserStatus()] # List[UserStatus] | Filter users by account status. When omitted, `ACTIVE`, `INVITED`, and `EXPIRED` users are returned. Can be specified multiple times to filter by multiple statuses (e.g., `?status=ACTIVE&status=INVITED`).  (optional)

    try:
        # List users
        api_response = api_instance.list_users(limit=limit, cursor=cursor, email=email, status=status)
        print("The response of UsersApi->list_users:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling UsersApi->list_users: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 
 **email** | **str**| Filter users by email address (case-insensitive partial match, up to 255 characters). Results are scoped to users visible to the caller.  | [optional] 
 **status** | [**List[UserStatus]**](UserStatus.md)| Filter users by account status. When omitted, &#x60;ACTIVE&#x60;, &#x60;INVITED&#x60;, and &#x60;EXPIRED&#x60; users are returned. Can be specified multiple times to filter by multiple statuses (e.g., &#x60;?status&#x3D;ACTIVE&amp;status&#x3D;INVITED&#x60;).  | [optional] 

### Return type

[**ListUsersResponse**](ListUsersResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of account user objects |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **resend_user_invitation**
> resend_user_invitation(user_id)

Resend a user invitation

Resend a pending email invitation to the recipient's address. An unexpired
invitation keeps its link. An expired invitation receives a new link.
Arize SaaS checks the domain before replacing an expired link
(422 if disposable).

The target must have a stored pending invitation (`INVITED` or `EXPIRED`).
Returns 400 if the user has already verified their account or has no
pending invitation.
Accounts that require SAML are supported. New recipients receive a SAML
sign-in link. Recipients who already belong to another account are
offered the account-move flow.
Returns 400 if the recipient's email domain can no longer be invited to this
account.

A 204 response means the email dispatch was accepted. If delivery fails,
retry the resend request later.

Requires account admin or member role, or USER_CREATE permission, subject
to the requested-role limit.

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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    user_id = 'VXNlcjoxMjM0NQ==' # str | The unique user identifier (base64)

    try:
        # Resend a user invitation
        api_instance.resend_user_invitation(user_id)
    except Exception as e:
        print("Exception when calling UsersApi->resend_user_invitation: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **user_id** | **str**| The unique user identifier (base64) | 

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
**204** | Invitation resend accepted (no content) |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |
**503** | Service temporarily unavailable |  -  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **reset_user_password**
> reset_user_password(user_id)

Trigger a password-reset email for a user

Generates a reset token and sends the user a password-reset email with a 30-minute link.

- Requires account admin role.
- The target must be an active human account user with an Arize password. Returns 404 for
  users outside the account or users who are not active.
- Returns 400 when SAML/IdP login is enforced for the account or target email domain, when
  the target authenticates through another provider, or when the target has no password hash.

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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    user_id = 'VXNlcjoxMjM0NQ==' # str | The unique user identifier (base64)

    try:
        # Trigger a password-reset email for a user
        api_instance.reset_user_password(user_id)
    except Exception as e:
        print("Exception when calling UsersApi->reset_user_password: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **user_id** | **str**| The unique user identifier (base64) | 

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
**204** | Password-reset email sent successfully (no content). |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_user**
> User update_user(user_id, update_user_request)

Update a user

Update a user's display name and/or developer permission.

**Payload Requirements**
- At least one of `name` or `is_developer` must be provided.
- `name` must be 1–255 characters. Leading and trailing whitespace is stripped before
  validation. Whitespace-only values (e.g. `"   "`) are rejected with 422.
- Setting `is_developer` to its current value is a no-op (idempotent).

A non-object body, unknown fields, or fields with the wrong JSON type return 400. An empty
object or invalid field value returns 422.

**Example valid requests:**
```json
{ "name": "Jane Smith" }
{ "is_developer": true }
{ "name": "Jane Smith", "is_developer": false }
```

**Example invalid requests:**
- `{}` — at least one field must be provided
- `{ "name": "   " }` — name cannot be whitespace only

Updating `name` requires account admin role or USER_UPDATE permission.

Updating `is_developer` requires account admin role. Callers without account admin that include
`is_developer` in the body receive `403`.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>

### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.update_user_request import UpdateUserRequest
from arize._generated.api_client.models.user import User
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
    api_instance = arize._generated.api_client.UsersApi(api_client)
    user_id = 'VXNlcjoxMjM0NQ==' # str | The unique user identifier (base64)
    update_user_request = {"name":"Jane Smith","is_developer":false} # UpdateUserRequest | Body containing user update parameters. At least one field must be provided.

    try:
        # Update a user
        api_response = api_instance.update_user(user_id, update_user_request)
        print("The response of UsersApi->update_user:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling UsersApi->update_user: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **user_id** | **str**| The unique user identifier (base64) | 
 **update_user_request** | [**UpdateUserRequest**](UpdateUserRequest.md)| Body containing user update parameters. At least one field must be provided. | 

### Return type

[**User**](User.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An account user object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

