# arize._generated.api_client.DashboardsApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**add_dashboard_tags**](DashboardsApi.md#add_dashboard_tags) | **POST** /v2/dashboards/{dashboard_id}/tags | Attach tags to a dashboard
[**create_dashboard**](DashboardsApi.md#create_dashboard) | **POST** /v2/dashboards | Create a dashboard
[**create_dashboard_widget**](DashboardsApi.md#create_dashboard_widget) | **POST** /v2/dashboards/{dashboard_id}/widgets | Create a dashboard widget
[**delete_dashboard**](DashboardsApi.md#delete_dashboard) | **DELETE** /v2/dashboards/{dashboard_id} | Delete a dashboard
[**delete_dashboard_widget**](DashboardsApi.md#delete_dashboard_widget) | **DELETE** /v2/dashboards/{dashboard_id}/widgets/{widget_id} | Delete a dashboard widget
[**get_dashboard**](DashboardsApi.md#get_dashboard) | **GET** /v2/dashboards/{dashboard_id} | Get a dashboard
[**get_dashboard_widget**](DashboardsApi.md#get_dashboard_widget) | **GET** /v2/dashboards/{dashboard_id}/widgets/{widget_id} | Get a dashboard widget
[**list_dashboard_tags**](DashboardsApi.md#list_dashboard_tags) | **GET** /v2/dashboards/{dashboard_id}/tags | List tags on a dashboard
[**list_dashboard_widgets**](DashboardsApi.md#list_dashboard_widgets) | **GET** /v2/dashboards/{dashboard_id}/widgets | List dashboard widgets
[**list_dashboards**](DashboardsApi.md#list_dashboards) | **GET** /v2/dashboards | List dashboards
[**update_dashboard**](DashboardsApi.md#update_dashboard) | **PATCH** /v2/dashboards/{dashboard_id} | Update a dashboard
[**update_dashboard_widget**](DashboardsApi.md#update_dashboard_widget) | **PATCH** /v2/dashboards/{dashboard_id}/widgets/{widget_id} | Update a dashboard widget


# **add_dashboard_tags**
> ListTagsResponse add_dashboard_tags(dashboard_id, add_tags_request)

Attach tags to a dashboard

Attach existing tags to a dashboard and return its complete tag list.
Attaching a tag that is already on the dashboard leaves the association unchanged.

Requires permission to update the dashboard and to read its tags. A
missing or inaccessible dashboard returns `404`. A caller who can read
the dashboard but lacks the required permissions receives `403`.

**Payload Requirements**
- `tag_ids` is required and must contain between 1 and 100 tag IDs.
- Invalid tag IDs, including IDs with invalid signatures, return `422`.
- Use tag IDs returned by the list tags or create tag API. Malformed IDs,
  missing tags, and tags from another space return `422`.
- Unrecognized fields return `422`.

**Valid example**
```json
{
  "tag_ids": ["<tag_id_returned_by_the_api>"]
}
```

**Invalid example** (an empty list returns `422`)
```json
{
  "tag_ids": []
}
```

<Warning>This endpoint is in alpha, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Warning>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.add_tags_request import AddTagsRequest
from arize._generated.api_client.models.list_tags_response import ListTagsResponse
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    add_tags_request = {"tag_ids":["<tag-id-from-list-or-create>"]} # AddTagsRequest | Body containing the IDs of the tags to attach to the resource

    try:
        # Attach tags to a dashboard
        api_response = api_instance.add_dashboard_tags(dashboard_id, add_tags_request)
        print("The response of DashboardsApi->add_dashboard_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->add_dashboard_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **add_tags_request** | [**AddTagsRequest**](AddTagsRequest.md)| Body containing the IDs of the tags to attach to the resource | 

### Return type

[**ListTagsResponse**](ListTagsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns the tags attached to the resource |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **create_dashboard**
> Dashboard create_dashboard(create_dashboard_request)

Create a dashboard

Create an empty dashboard in a space. The caller must have permission to
create dashboards in the target space. New dashboards start active, and
widgets are added separately.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_dashboard_request import CreateDashboardRequest
from arize._generated.api_client.models.dashboard import Dashboard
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    create_dashboard_request = {"space_id":"U3BhY2U6MTIzNDU=","name":"Production Overview","timezone":"America/Los_Angeles","start_time":"2024-01-01T00:00:00Z","end_time":"2024-01-08T00:00:00Z","time_series_data_granularity":"hour","time_range_key":"7d"} # CreateDashboardRequest | Body containing dashboard creation parameters

    try:
        # Create a dashboard
        api_response = api_instance.create_dashboard(create_dashboard_request)
        print("The response of DashboardsApi->create_dashboard:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->create_dashboard: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_dashboard_request** | [**CreateDashboardRequest**](CreateDashboardRequest.md)| Body containing dashboard creation parameters | 

### Return type

[**Dashboard**](Dashboard.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | Dashboard created |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **create_dashboard_widget**
> Widget create_dashboard_widget(dashboard_id, create_dashboard_widget_request)

Create a dashboard widget

Create a widget on a dashboard. The caller must have permission to update the
dashboard. If `grid_position` is omitted, the next available position is
assigned. New widgets are published by default.

`grid_position` uses 1-based CSS grid lines in the order
`[rowStart, colStart, rowEnd, colEnd]`. End lines must be greater than their
corresponding start lines, and `colEnd` must not exceed 13.

Comparison plots can reference an existing model baseline with
`comparison_model_baseline_id`. Creating custom or filtered baseline
definitions is not supported by this endpoint.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_dashboard_widget_request import CreateDashboardWidgetRequest
from arize._generated.api_client.models.widget import Widget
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    create_dashboard_widget_request = {"type":"TEXT","title":"Investigation notes","content":"## Findings\nReview the latest evaluation results."} # CreateDashboardWidgetRequest | Body containing dashboard widget creation parameters.

    try:
        # Create a dashboard widget
        api_response = api_instance.create_dashboard_widget(dashboard_id, create_dashboard_widget_request)
        print("The response of DashboardsApi->create_dashboard_widget:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->create_dashboard_widget: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **create_dashboard_widget_request** | [**CreateDashboardWidgetRequest**](CreateDashboardWidgetRequest.md)| Body containing dashboard widget creation parameters. | 

### Return type

[**Widget**](Widget.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | Returns one dashboard widget with its type-specific configuration. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_dashboard**
> delete_dashboard(dashboard_id)

Delete a dashboard

Delete a dashboard by its ID. The dashboard and its widgets will no longer
be available through this API. The caller must have permission to delete
the dashboard.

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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.

    try:
        # Delete a dashboard
        api_instance.delete_dashboard(dashboard_id)
    except Exception as e:
        print("Exception when calling DashboardsApi->delete_dashboard: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 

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
**204** | Dashboard deleted successfully. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_dashboard_widget**
> delete_dashboard_widget(dashboard_id, widget_id)

Delete a dashboard widget

Delete a draft or published widget from its dashboard. The widget must
belong to the specified dashboard, and the caller must have permission
to update that dashboard.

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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    widget_id = 'TGluZUNoYXJ0V2lkZ2V0OjEyMzQ1' # str | The Relay global ID of the widget.

    try:
        # Delete a dashboard widget
        api_instance.delete_dashboard_widget(dashboard_id, widget_id)
    except Exception as e:
        print("Exception when calling DashboardsApi->delete_dashboard_widget: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **widget_id** | **str**| The Relay global ID of the widget. | 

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
**204** | Widget successfully deleted. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_dashboard**
> Dashboard get_dashboard(dashboard_id)

Get a dashboard

Get a dashboard by its ID. The dashboard includes its tags and published widget summaries.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.dashboard import Dashboard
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.

    try:
        # Get a dashboard
        api_response = api_instance.get_dashboard(dashboard_id)
        print("The response of DashboardsApi->get_dashboard:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->get_dashboard: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 

### Return type

[**Dashboard**](Dashboard.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a dashboard with its tags and published widgets. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_dashboard_widget**
> Widget get_dashboard_widget(dashboard_id, widget_id)

Get a dashboard widget

Get a widget, including its saved configuration, from a dashboard. Draft and
published widgets can be read. The widget must belong to the specified
dashboard, and the caller must have permission to read that dashboard.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.widget import Widget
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    widget_id = 'TGluZUNoYXJ0V2lkZ2V0OjEyMzQ1' # str | The Relay global ID of the widget.

    try:
        # Get a dashboard widget
        api_response = api_instance.get_dashboard_widget(dashboard_id, widget_id)
        print("The response of DashboardsApi->get_dashboard_widget:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->get_dashboard_widget: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **widget_id** | **str**| The Relay global ID of the widget. | 

### Return type

[**Widget**](Widget.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns one dashboard widget with its type-specific configuration. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_dashboard_tags**
> ListTagsResponse list_dashboard_tags(dashboard_id)

List tags on a dashboard

List the tags attached to a dashboard.

Tags are shared within the space, so the same tag may appear on many
resources. A dashboard with no tags returns an empty list rather than a
404.

Requires read access to the dashboard. A caller who cannot read it receives
`404`, identical to the response for a dashboard that does not exist.

Also requires permission to read tags on the dashboard. A caller who can read the
dashboard but lacks that permission receives `403`.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_tags_response import ListTagsResponse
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.

    try:
        # List tags on a dashboard
        api_response = api_instance.list_dashboard_tags(dashboard_id)
        print("The response of DashboardsApi->list_dashboard_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->list_dashboard_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 

### Return type

[**ListTagsResponse**](ListTagsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns the tags attached to the resource |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_dashboard_widgets**
> ListDashboardWidgetsResponse list_dashboard_widgets(dashboard_id, type=type, creation_status=creation_status, limit=limit, cursor=cursor)

List dashboard widgets

List the widgets on a dashboard as summaries (id, title, type, and parent
dashboard). Use [Get a dashboard widget](#tag/Dashboards/operation/get_dashboard_widget)
to retrieve a widget's full configuration. The caller must have permission to
read the dashboard.

Only published widgets are returned by default. Set `creation_status` to
`DRAFT` to list draft widgets instead. Use `type` to return only widgets of one
type. Results use cursor-based pagination.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_dashboard_widgets_response import ListDashboardWidgetsResponse
from arize._generated.api_client.models.widget_creation_status import WidgetCreationStatus
from arize._generated.api_client.models.widget_type import WidgetType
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    type = arize._generated.api_client.WidgetType() # WidgetType | Filter widgets by type, for example `LINE_CHART`. If omitted, widgets of every type are returned. (optional)
    creation_status = arize._generated.api_client.WidgetCreationStatus() # WidgetCreationStatus | Filter widgets by creation status, either `DRAFT` or `PUBLISHED`. Defaults to `PUBLISHED` if omitted. (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List dashboard widgets
        api_response = api_instance.list_dashboard_widgets(dashboard_id, type=type, creation_status=creation_status, limit=limit, cursor=cursor)
        print("The response of DashboardsApi->list_dashboard_widgets:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->list_dashboard_widgets: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **type** | [**WidgetType**](.md)| Filter widgets by type, for example &#x60;LINE_CHART&#x60;. If omitted, widgets of every type are returned. | [optional] 
 **creation_status** | [**WidgetCreationStatus**](.md)| Filter widgets by creation status, either &#x60;DRAFT&#x60; or &#x60;PUBLISHED&#x60;. Defaults to &#x60;PUBLISHED&#x60; if omitted. | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListDashboardWidgetsResponse**](ListDashboardWidgetsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of widget summaries for the dashboard. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_dashboards**
> ListDashboardsResponse list_dashboards(space_id=space_id, space_name=space_name, name=name, status=status, sort_column=sort_column, sort_dir=sort_dir, limit=limit, cursor=cursor)

List dashboards

List the dashboards the user has access to, including their tags but not
their widgets. Use [Get a dashboard](#tag/Dashboards/operation/get_dashboard)
to retrieve a dashboard's widgets. Only dashboards the caller has permission
to read are returned.

Set `space_id` to list the dashboards in a single space. If omitted,
dashboards are listed across all spaces the caller can read. Use
`space_name` to narrow results to spaces whose name contains the given string.

Only active dashboards are returned by default. Set `status` to `INACTIVE` to
list inactive dashboards instead. Use `name` to search by name, and `sort_column`
and `sort_dir` to control ordering. Results use cursor-based pagination.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_dashboards_response import ListDashboardsResponse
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    space_id = 'U3BhY2U6MTIzNDU=' # str | Filter search results to a particular space ID (optional)
    space_name = 'my-space' # str | Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  (optional)
    name = 'production' # str | Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, `name=prod` matches \"production\", \"my-prod-dataset\", etc. If omitted, no name filtering is applied and all resources are returned.  (optional)
    status = ACTIVE # str | Filter dashboards by status, either `ACTIVE` or `INACTIVE`. Defaults to `ACTIVE` if omitted. Deleted dashboards are never returned.  (optional) (default to ACTIVE)
    sort_column = NAME # str | The column to sort dashboards by, either `NAME` or `CREATED_AT`. Defaults to `NAME` if omitted. (optional) (default to NAME)
    sort_dir = ASC # str | The sort direction, either `ASC` or `DESC`. Defaults to `ASC` if omitted. (optional) (default to ASC)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List dashboards
        api_response = api_instance.list_dashboards(space_id=space_id, space_name=space_name, name=name, status=status, sort_column=sort_column, sort_dir=sort_dir, limit=limit, cursor=cursor)
        print("The response of DashboardsApi->list_dashboards:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->list_dashboards: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **space_id** | **str**| Filter search results to a particular space ID | [optional] 
 **space_name** | **str**| Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  | [optional] 
 **name** | **str**| Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, &#x60;name&#x3D;prod&#x60; matches \&quot;production\&quot;, \&quot;my-prod-dataset\&quot;, etc. If omitted, no name filtering is applied and all resources are returned.  | [optional] 
 **status** | **str**| Filter dashboards by status, either &#x60;ACTIVE&#x60; or &#x60;INACTIVE&#x60;. Defaults to &#x60;ACTIVE&#x60; if omitted. Deleted dashboards are never returned.  | [optional] [default to ACTIVE]
 **sort_column** | **str**| The column to sort dashboards by, either &#x60;NAME&#x60; or &#x60;CREATED_AT&#x60;. Defaults to &#x60;NAME&#x60; if omitted. | [optional] [default to NAME]
 **sort_dir** | **str**| The sort direction, either &#x60;ASC&#x60; or &#x60;DESC&#x60;. Defaults to &#x60;ASC&#x60; if omitted. | [optional] [default to ASC]
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListDashboardsResponse**](ListDashboardsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of dashboards in the space. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_dashboard**
> Dashboard update_dashboard(dashboard_id, update_dashboard_request)

Update a dashboard

Update a dashboard's name and time settings. The caller must have permission to
update the dashboard. Only the fields included in the request are changed. Set
`timezone`, `start_time`, `end_time`, or `time_series_data_granularity` to `null`
to clear it. The updated dashboard is returned with its tags and published widget
summaries.

To remove a dashboard, use the delete operation instead.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.dashboard import Dashboard
from arize._generated.api_client.models.update_dashboard_request import UpdateDashboardRequest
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    update_dashboard_request = {"name":"Production Overview","time_range_key":"14d"} # UpdateDashboardRequest | Body containing the dashboard fields to update

    try:
        # Update a dashboard
        api_response = api_instance.update_dashboard(dashboard_id, update_dashboard_request)
        print("The response of DashboardsApi->update_dashboard:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->update_dashboard: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **update_dashboard_request** | [**UpdateDashboardRequest**](UpdateDashboardRequest.md)| Body containing the dashboard fields to update | 

### Return type

[**Dashboard**](Dashboard.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a dashboard with its tags and published widgets. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_dashboard_widget**
> Widget update_dashboard_widget(dashboard_id, widget_id, update_dashboard_widget_request)

Update a dashboard widget

Update a draft or published widget on its dashboard and return the complete
saved widget. The caller must have permission to update that dashboard.

Omitted fields keep their current values. Pass null to clear a nullable
field, or an empty array to clear an array. Supplied arrays and nested
configurations replace the existing values in full. Plot and column
replacements use the corresponding request shapes and receive new IDs.

The widget's saved type determines which fields are accepted. Sending
`type`, `id`, `dashboard_id`, `created_at`, `creator_user_id`, or a field
belonging to another widget type returns a 400 response.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.update_dashboard_widget_request import UpdateDashboardWidgetRequest
from arize._generated.api_client.models.widget import Widget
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
    api_instance = arize._generated.api_client.DashboardsApi(api_client)
    dashboard_id = 'RGFzaGJvYXJkOjEyMzQ1' # str | The Relay global ID of the dashboard.
    widget_id = 'TGluZUNoYXJ0V2lkZ2V0OjEyMzQ1' # str | The Relay global ID of the widget.
    update_dashboard_widget_request = {"title":"Evaluation summary","grid_position":[1,1,5,7]} # UpdateDashboardWidgetRequest | Settings to change on the widget.

    try:
        # Update a dashboard widget
        api_response = api_instance.update_dashboard_widget(dashboard_id, widget_id, update_dashboard_widget_request)
        print("The response of DashboardsApi->update_dashboard_widget:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling DashboardsApi->update_dashboard_widget: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **dashboard_id** | **str**| The Relay global ID of the dashboard. | 
 **widget_id** | **str**| The Relay global ID of the widget. | 
 **update_dashboard_widget_request** | [**UpdateDashboardWidgetRequest**](UpdateDashboardWidgetRequest.md)| Settings to change on the widget. | 

### Return type

[**Widget**](Widget.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns one dashboard widget with its type-specific configuration. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

