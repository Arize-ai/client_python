# arize._generated.api_client.MonitorsApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**add_monitor_tags**](MonitorsApi.md#add_monitor_tags) | **POST** /v2/monitors/{monitor_id}/tags | Attach tags to a monitor
[**create_monitor**](MonitorsApi.md#create_monitor) | **POST** /v2/monitors | Create a monitor
[**delete_monitor**](MonitorsApi.md#delete_monitor) | **DELETE** /v2/monitors/{monitor_id} | Delete a monitor
[**get_monitor**](MonitorsApi.md#get_monitor) | **GET** /v2/monitors/{monitor_id} | Get a monitor
[**list_monitor_tags**](MonitorsApi.md#list_monitor_tags) | **GET** /v2/monitors/{monitor_id}/tags | List tags on a monitor
[**list_monitors**](MonitorsApi.md#list_monitors) | **GET** /v2/monitors | List monitors
[**remove_monitor_tags**](MonitorsApi.md#remove_monitor_tags) | **DELETE** /v2/monitors/{monitor_id}/tags | Detach tags from a monitor
[**update_monitor**](MonitorsApi.md#update_monitor) | **PATCH** /v2/monitors/{monitor_id} | Update a monitor


# **add_monitor_tags**
> ListTagsResponse add_monitor_tags(monitor_id, add_tags_request)

Attach tags to a monitor

Attach one or more existing tags to a monitor.

**Payload Requirements**
- `tag_ids` is required and must contain between 1 and 100 tag IDs.
- Invalid tag IDs, including IDs with invalid signatures, return `422`.
- Every tag must already exist and belong to the same space as the
  monitor. A tag from another space returns `422`.
- Attaching a tag that is already attached is idempotent, so the same
  request can be retried safely.
- Unrecognized fields are rejected with `422` rather than ignored.

Returns `200` with the monitor's complete tag list, not `201`: attaching
an existing tag creates no new resource.

Because the response lists every tag on the resource, the caller also needs
permission to read tags on it. Without that permission the request fails
with `403` and no tags are attached.

**Valid example**
```json
{
  "tag_ids": ["VGFnOjEyMzQ1", "VGFnOjEyMzQ2"]
}
```

**Invalid example** (empty list)
```json
{
  "tag_ids": []
}
```
```json
{
  "type": "https://arize.com/docs/ax/rest-reference/errors#validation-error",
  "title": "Unprocessable Entity",
  "status": 422,
  "detail": "tag_ids must contain at least 1 tag ID",
  "request_id": "req_01HZY6X8E7"
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    monitor_id = 'TW9uaXRvcjoxMjM=' # str | The unique monitor identifier (base64)
    add_tags_request = {"tag_ids":["<tag-id-from-list-or-create>"]} # AddTagsRequest | Body containing the IDs of the tags to attach to the resource

    try:
        # Attach tags to a monitor
        api_response = api_instance.add_monitor_tags(monitor_id, add_tags_request)
        print("The response of MonitorsApi->add_monitor_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->add_monitor_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **monitor_id** | **str**| The unique monitor identifier (base64) | 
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

# **create_monitor**
> Monitor create_monitor(create_monitor_request)

Create a monitor

Create a monitor on a project: `TRACING` on an LLM tracing project, or
`DATA_QUALITY`, `PERFORMANCE`, `CUSTOM_METRIC` or `DRIFT` on an ML
project. The monitor is published and starts evaluating immediately,
and the response matches `GET /v2/monitors/{monitor_id}`.

**Payload Requirements**
- `type`, `project_id`, `name` and `threshold` are required, with
  `metric` and `dimension` for `TRACING` and `DATA_QUALITY`, `metric`
  for `PERFORMANCE`, `custom_metric_id` for `CUSTOM_METRIC`, and
  `metric`, `dimension` and `baseline_config` for `DRIFT`.
  Field-level limits are documented on each field, and a number outside
  its documented range returns `422`.
- `project_id` must be a project of the kind `type` needs that is not
  an Arize demo project.
- `dimension.name` and each filter's name must match the project's
  data exactly: recent tracing data for `TRACING`, production data for
  `DRIFT`, and the monitored `environment` for the other ML types. A
  `CUSTOM_BASELINE` reads production data, so its filters and the
  monitored dimension must also be in production data. Dictionary
  fields cannot be monitored or filtered. Embedding features can be
  monitored only by `DRIFT` and cannot be filtered.
- `metric` must suit the dimension; each request's `metric` field
  lists the metrics each kind of dimension supports.
- `DATA_QUALITY` monitors require `baseline_config` for `NEW_VALUES`
  and `MISSING_VALUES` and reject it otherwise, and `DRIFT` monitors
  always require it. `MODEL_BASELINE` requires the project to have a
  primary baseline, and every `model_versions` entry, in the request
  and in `baseline_config`, must be a version of the project.
- A `PERFORMANCE` metric must be one the project's data supports.
  `positive_class_value` is required when the metric or custom metric
  needs a positive class and the project has none configured, and is
  rejected when it uses none. `metric_at_ranking_k_value` is required
  for ranking metrics computed at `k` and rejected otherwise.
- `custom_metric_id` must name an active custom metric that the
  caller can read, in the project's space, defined for this project or
  for the whole space. A malformed ID returns `400`. A missing,
  inactive, deleted or out-of-scope custom metric returns `404`, not
  `422`.
- `INTEGRATION` and `WEBHOOK` destinations require a plan with alert
  integrations and must belong to the project's organization.
- Unknown fields, `null` values and system-managed fields (`id`,
  `status`, `created_at` and so on) are rejected.

Structural problems return `400`, and values that break a rule above
return `422`, including a project of the wrong kind for `type`. A
project or custom metric that does not exist or that the caller cannot
read returns `404`. A caller who can read the project but cannot
create monitors in it gets `403` before the body is validated. A `5xx`
does not guarantee the monitor was not created, so list the project's
monitors by `name` before retrying.

**Valid example**
```json
{
  "type": "TRACING",
  "project_id": "TW9kZWw6MTIz",
  "name": "Root span latency p95",
  "metric": "P95",
  "dimension": { "category": "SPAN_ATTRIBUTE", "name": "latency_ms" },
  "threshold": { "type": "MANUAL_SINGLE", "operator": "GREATER_THAN", "value": 2000 },
  "evaluation_window_length_seconds": 3600,
  "filters": [
    {
      "dimension": { "category": "SPAN_ATTRIBUTE", "name": "parent_id" },
      "operator": "EQUALS",
      "values": ["NULL"]
    }
  ],
  "notification_configs": [
    { "type": "EMAIL", "email_address": "oncall@example.com" }
  ]
}
```

**Invalid example** (a system-managed field, and a range whose lower
bound uses an upper-bound operator)
```json
{
  "id": "TW9uaXRvcjo0NTY=",
  "type": "TRACING",
  "project_id": "TW9kZWw6MTIz",
  "name": "Hallucination rate",
  "metric": "AVG",
  "dimension": { "category": "LLM_EVAL", "name": "eval.hallucination.score" },
  "threshold": {
    "type": "MANUAL_RANGE",
    "lower": { "operator": "LESS_THAN", "value": 0.2 },
    "upper": { "operator": "LESS_THAN", "value": 0.8 }
  }
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.create_monitor_request import CreateMonitorRequest
from arize._generated.api_client.models.monitor import Monitor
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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    create_monitor_request = {"type":"TRACING","project_id":"TW9kZWw6MTIz","name":"Root span latency p95","metric":"P95","dimension":{"category":"SPAN_ATTRIBUTE","name":"latency_ms"},"threshold":{"type":"MANUAL_SINGLE","operator":"GREATER_THAN","value":2000},"evaluation_window_length_seconds":3600,"filters":[{"dimension":{"category":"SPAN_ATTRIBUTE","name":"parent_id"},"operator":"EQUALS","values":["NULL"]}],"notification_configs":[{"type":"EMAIL","email_address":"oncall@example.com"}]} # CreateMonitorRequest | The monitor to create. `type` selects the variant.

    try:
        # Create a monitor
        api_response = api_instance.create_monitor(create_monitor_request)
        print("The response of MonitorsApi->create_monitor:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->create_monitor: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_monitor_request** | [**CreateMonitorRequest**](CreateMonitorRequest.md)| The monitor to create. &#x60;type&#x60; selects the variant. | 

### Return type

[**Monitor**](Monitor.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | Returns a single monitor object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions, the account&#39;s plan doesn&#39;t include this capability, or the account has reached its plan&#39;s limit |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_monitor**
> delete_monitor(monitor_id)

Delete a monitor

Delete a monitor by its ID. The monitor stops evaluating and sending
notifications, and no longer appears in get or list responses. A deleted
monitor cannot be restored through the API.

A caller who can read the monitor but not delete it gets `403`. A
monitor that does not exist, was already deleted, or is on a project the
caller cannot read returns `404`, so deleting the same monitor twice
returns `404` the second time.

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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    monitor_id = 'TW9uaXRvcjoxMjM=' # str | The unique monitor identifier (base64)

    try:
        # Delete a monitor
        api_instance.delete_monitor(monitor_id)
    except Exception as e:
        print("Exception when calling MonitorsApi->delete_monitor: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **monitor_id** | **str**| The unique monitor identifier (base64) | 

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
**204** | Monitor successfully deleted |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_monitor**
> Monitor get_monitor(monitor_id)

Get a monitor

Get a monitor by its ID.

The response shape varies by `type` (`data_quality`, `performance`,
`drift`, `custom_metric`, `tracing`)

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.monitor import Monitor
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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    monitor_id = 'TW9uaXRvcjoxMjM=' # str | The unique monitor identifier (base64)

    try:
        # Get a monitor
        api_response = api_instance.get_monitor(monitor_id)
        print("The response of MonitorsApi->get_monitor:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->get_monitor: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **monitor_id** | **str**| The unique monitor identifier (base64) | 

### Return type

[**Monitor**](Monitor.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a single monitor object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_monitor_tags**
> ListTagsResponse list_monitor_tags(monitor_id)

List tags on a monitor

List the tags attached to a monitor.

Tags are shared within the space, so the same tag may appear on many
resources. A monitor with no tags returns an empty list rather than a
404.

Requires read access to the monitor. A caller who cannot read it receives
`404`, identical to the response for a monitor that does not exist.

Also requires permission to read tags on the monitor. A caller who can read the
monitor but lacks that permission receives `403`.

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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    monitor_id = 'TW9uaXRvcjoxMjM=' # str | The unique monitor identifier (base64)

    try:
        # List tags on a monitor
        api_response = api_instance.list_monitor_tags(monitor_id)
        print("The response of MonitorsApi->list_monitor_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->list_monitor_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **monitor_id** | **str**| The unique monitor identifier (base64) | 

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

# **list_monitors**
> ListMonitorsResponse list_monitors(space_id=space_id, space_name=space_name, name=name, project_id=project_id, project_name=project_name, type=type, status=status, notifications_enabled=notifications_enabled, dimension_category=dimension_category, dimension_name=dimension_name, data_quality_metric=data_quality_metric, performance_metric=performance_metric, drift_metric=drift_metric, custom_metric_id=custom_metric_id, limit=limit, cursor=cursor)

List monitors

List monitors the caller can read, with filtering and cursor-based
pagination. Results are ordered by creation time, newest first.
Deleted and draft monitors are excluded.

The shape of each returned monitor varies by `type` (`DATA_QUALITY`,
`PERFORMANCE`, `DRIFT`, `CUSTOM_METRIC`, `TRACING`).

All filters are optional and compose with AND semantics (a monitor
must match every provided filter). When a filter is omitted, no
filtering is applied for that field. Filters that cannot be satisfied
together — a metric filter from one family combined with a `type` from
another, or two metric filters from different families — are valid
input and return a `200` with an empty `monitors` array, as does any
other combination that simply matches nothing.

The four name filters do not all match the same way. `name` and
`space_name` are case-insensitive substring searches, so `name=prod`
matches "production". `project_name` and `dimension_name` are exact,
case-sensitive matches. For `dimension_name`, use the `dimension.name`
a returned monitor shows.

An identifier that is not a well-formed ID of the expected kind
returns a `400`. A well-formed `space_id`, `project_id`, or
`custom_metric_id` that either does not exist or is not readable by
the caller returns the same `404` in both cases, so the response never
reveals whether the referenced resource exists.

A caller whose credentials grant monitor read access in no space at
all receives a `403`.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.data_quality_metric import DataQualityMetric
from arize._generated.api_client.models.dimension_category import DimensionCategory
from arize._generated.api_client.models.drift_metric import DriftMetric
from arize._generated.api_client.models.list_monitors_response import ListMonitorsResponse
from arize._generated.api_client.models.monitor_status import MonitorStatus
from arize._generated.api_client.models.monitor_type import MonitorType
from arize._generated.api_client.models.performance_metric import PerformanceMetric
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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    space_id = 'U3BhY2U6MTIzNDU=' # str | Filter search results to a particular space ID (optional)
    space_name = 'my-space' # str | Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  (optional)
    name = 'production' # str | Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, `name=prod` matches \"production\", \"my-prod-dataset\", etc. If omitted, no name filtering is applied and all resources are returned.  (optional)
    project_id = 'TW9kZWw6MTIzOmFCY0Q=' # str | Filter results to resources associated with a specific project (base64 identifier). If omitted, results are not filtered by project.  (optional)
    project_name = 'my-llm-app' # str | Exact-match filter on the name of the project the monitor's primary metric is computed over. Unlike `name` and `space_name`, this is an exact (case-sensitive) match, not a substring search. If omitted, no project name filtering is applied.  (optional)
    type = arize._generated.api_client.MonitorType() # MonitorType | Filter by monitor type. Types are exact: `DATA_QUALITY` does not include `TRACING` monitors, and `PERFORMANCE` does not include `CUSTOM_METRIC` monitors. If omitted, monitors of all types are returned.  (optional)
    status = arize._generated.api_client.MonitorStatus() # MonitorStatus | Filter by the monitor's current evaluation state (`TRIGGERED`, `CLEARED`, or `NO_DATA`). If omitted, monitors in every state are returned.  (optional)
    notifications_enabled = true # bool | Filter by whether notifications fire on a triggered transition. `true` returns only monitors with notifications enabled; `false` returns only monitors with notifications disabled. If omitted, monitors are returned regardless of notification state.  (optional)
    dimension_category = arize._generated.api_client.DimensionCategory() # DimensionCategory | Filter to monitors whose metric is computed over a dimension of this category. Values copied from a returned monitor's `dimension.category` work as filters. If omitted, no dimension category filtering is applied.  (optional)
    dimension_name = 'eval.Hallucination.label' # str | Exact-match filter on the name of the dimension the monitor's metric is computed over. Values copied from a returned monitor's `dimension.name` work as filters. If omitted, no dimension name filtering is applied.  (optional)
    data_quality_metric = arize._generated.api_client.DataQualityMetric() # DataQualityMetric | Filter to monitors computing this data quality metric. Matches both `DATA_QUALITY` and `TRACING` monitors; combine with `type` to narrow to one of them. If omitted, no data quality metric filtering is applied.  (optional)
    performance_metric = arize._generated.api_client.PerformanceMetric() # PerformanceMetric | Filter to `PERFORMANCE` monitors computing this performance metric. Does not match `CUSTOM_METRIC` monitors. If omitted, no performance metric filtering is applied.  (optional)
    drift_metric = arize._generated.api_client.DriftMetric() # DriftMetric | Filter to `DRIFT` monitors computing this drift metric. If omitted, no drift metric filtering is applied.  (optional)
    custom_metric_id = 'Q3VzdG9tTWV0cmljOjEyMzQ1' # str | Filter to `CUSTOM_METRIC` monitors evaluating this custom metric (base64 identifier). If omitted, no custom metric filtering is applied.  (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List monitors
        api_response = api_instance.list_monitors(space_id=space_id, space_name=space_name, name=name, project_id=project_id, project_name=project_name, type=type, status=status, notifications_enabled=notifications_enabled, dimension_category=dimension_category, dimension_name=dimension_name, data_quality_metric=data_quality_metric, performance_metric=performance_metric, drift_metric=drift_metric, custom_metric_id=custom_metric_id, limit=limit, cursor=cursor)
        print("The response of MonitorsApi->list_monitors:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->list_monitors: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **space_id** | **str**| Filter search results to a particular space ID | [optional] 
 **space_name** | **str**| Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  | [optional] 
 **name** | **str**| Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, &#x60;name&#x3D;prod&#x60; matches \&quot;production\&quot;, \&quot;my-prod-dataset\&quot;, etc. If omitted, no name filtering is applied and all resources are returned.  | [optional] 
 **project_id** | **str**| Filter results to resources associated with a specific project (base64 identifier). If omitted, results are not filtered by project.  | [optional] 
 **project_name** | **str**| Exact-match filter on the name of the project the monitor&#39;s primary metric is computed over. Unlike &#x60;name&#x60; and &#x60;space_name&#x60;, this is an exact (case-sensitive) match, not a substring search. If omitted, no project name filtering is applied.  | [optional] 
 **type** | [**MonitorType**](.md)| Filter by monitor type. Types are exact: &#x60;DATA_QUALITY&#x60; does not include &#x60;TRACING&#x60; monitors, and &#x60;PERFORMANCE&#x60; does not include &#x60;CUSTOM_METRIC&#x60; monitors. If omitted, monitors of all types are returned.  | [optional] 
 **status** | [**MonitorStatus**](.md)| Filter by the monitor&#39;s current evaluation state (&#x60;TRIGGERED&#x60;, &#x60;CLEARED&#x60;, or &#x60;NO_DATA&#x60;). If omitted, monitors in every state are returned.  | [optional] 
 **notifications_enabled** | **bool**| Filter by whether notifications fire on a triggered transition. &#x60;true&#x60; returns only monitors with notifications enabled; &#x60;false&#x60; returns only monitors with notifications disabled. If omitted, monitors are returned regardless of notification state.  | [optional] 
 **dimension_category** | [**DimensionCategory**](.md)| Filter to monitors whose metric is computed over a dimension of this category. Values copied from a returned monitor&#39;s &#x60;dimension.category&#x60; work as filters. If omitted, no dimension category filtering is applied.  | [optional] 
 **dimension_name** | **str**| Exact-match filter on the name of the dimension the monitor&#39;s metric is computed over. Values copied from a returned monitor&#39;s &#x60;dimension.name&#x60; work as filters. If omitted, no dimension name filtering is applied.  | [optional] 
 **data_quality_metric** | [**DataQualityMetric**](.md)| Filter to monitors computing this data quality metric. Matches both &#x60;DATA_QUALITY&#x60; and &#x60;TRACING&#x60; monitors; combine with &#x60;type&#x60; to narrow to one of them. If omitted, no data quality metric filtering is applied.  | [optional] 
 **performance_metric** | [**PerformanceMetric**](.md)| Filter to &#x60;PERFORMANCE&#x60; monitors computing this performance metric. Does not match &#x60;CUSTOM_METRIC&#x60; monitors. If omitted, no performance metric filtering is applied.  | [optional] 
 **drift_metric** | [**DriftMetric**](.md)| Filter to &#x60;DRIFT&#x60; monitors computing this drift metric. If omitted, no drift metric filtering is applied.  | [optional] 
 **custom_metric_id** | **str**| Filter to &#x60;CUSTOM_METRIC&#x60; monitors evaluating this custom metric (base64 identifier). If omitted, no custom metric filtering is applied.  | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListMonitorsResponse**](ListMonitorsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of monitor objects |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **remove_monitor_tags**
> RemoveTagsResponse remove_monitor_tags(monitor_id, remove_tags_request)

Detach tags from a monitor

Detach one or more tags from a monitor.

**Payload Requirements**
- `tag_ids` is required and must contain between 1 and 100 tag IDs.
- A tag ID that is not currently attached is reported in `not_deleted`
  rather than causing the whole request to fail.
- Unrecognized fields are rejected with `400`.

Returns a `200` with `completed`, `deleted`, and `not_deleted` for the
requested tag IDs.

**Valid example**
```json
{
  "tag_ids": ["VGFnOjEyMzQ1", "VGFnOjEyMzQ2"]
}
```

**Invalid example** (empty list)
```json
{
  "tag_ids": []
}
```
```json
{
  "type": "https://arize.com/docs/ax/rest-reference/errors#validation-error",
  "title": "Unprocessable Entity",
  "status": 422,
  "detail": "tag_ids must contain at least 1 tag ID",
  "request_id": "req_01HZY6X8E7"
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.remove_tags_request import RemoveTagsRequest
from arize._generated.api_client.models.remove_tags_response import RemoveTagsResponse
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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    monitor_id = 'TW9uaXRvcjoxMjM=' # str | The unique monitor identifier (base64)
    remove_tags_request = {"tag_ids":["VGFnOjEyMzQ1","VGFnOjEyMzQ2"]} # RemoveTagsRequest | Body containing the IDs of the tags to detach from the resource

    try:
        # Detach tags from a monitor
        api_response = api_instance.remove_monitor_tags(monitor_id, remove_tags_request)
        print("The response of MonitorsApi->remove_monitor_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->remove_monitor_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **monitor_id** | **str**| The unique monitor identifier (base64) | 
 **remove_tags_request** | [**RemoveTagsRequest**](RemoveTagsRequest.md)| Body containing the IDs of the tags to detach from the resource | 

### Return type

[**RemoveTagsResponse**](RemoveTagsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Reports which tags were detached and which were not attached |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_monitor**
> Monitor update_monitor(monitor_id, update_monitor_request)

Update a monitor

Change a monitor's configuration in place, for any monitor type. Send
only the fields to change. The response is the monitor after the
change, in the shape `GET /v2/monitors/{monitor_id}` returns.

**Payload Requirements**
- At least one field. An omitted field keeps its stored value.
- `null` clears `notes`, `downtime` and `scheduled_runtime`. A cleared
  `scheduled_runtime` is the disabled schedule a new monitor gets.
  `null` is rejected on every other field.
- `notification_configs`, `filters` and `model_versions` replace the
  stored lists, and `[]` removes every entry when a `GET` shows any.
  `baseline_config` replaces the whole comparison dataset. In
  `filters`, `model_versions` and `baseline_config`, a list or window
  equal to the one a `GET` returns is not a change and keeps what is
  stored. A changed list keeps each entry sent as a `GET` shows it as
  stored and removes each stored filter it does not send, including one
  a `GET` does not show.
- A field sent with the value the monitor already has is not a change.
  Sending back the updatable fields a `GET` returned changes none of
  them and returns `200`. Remove the read-only fields first, such as
  `id`, `status` and the `url` of each `WEBHOOK` entry in
  `notification_configs`.
- Each changed field must meet the rule documented on it, the same rule
  `POST /v2/monitors` applies. Stored fields the request does not
  change are not checked again, and neither are the entries and the
  window of a changed list or comparison dataset that a `GET` shows.
- `manual_evaluation_enabled: true` cannot be combined with an enabled
  schedule or with downtime, whether stored or sent in the same
  request, so clear them in the same request. Notes that use
  `{{threshold2.*}}` variables require a range threshold, so a change
  to a single threshold must also send `notes` without them.
- `type`, `project_id`, `metric`, `dimension`, `environment`,
  `custom_metric_id`, `positive_class_value` and
  `metric_at_ranking_k_value` are fixed when the monitor is created and
  are rejected. Unknown fields and system-managed fields (`id`,
  `status`, `created_at` and so on) are rejected too.
- `model_versions` is rejected on `TRACING` monitors, and
  `baseline_config` on monitors without a comparison dataset.
  `baseline_config` cannot switch between `MODEL_BASELINE` and
  `CUSTOM_BASELINE`.
- `INTEGRATION` and `WEBHOOK` destinations require a plan with alert
  integrations and must belong to the project's organization. Turning
  notifications back on for a monitor that has one also requires alert
  integrations.
- Monitors on Arize demo projects cannot be changed.

A plan without monitors can still send `notifications_enabled: false`
on its own to stop a monitor's notifications. Any other change returns
`403`.

Structural problems and fields that cannot be changed return `400`.
Values that break a rule above, including a field that does not apply
to the monitor and a change of `baseline_config.type`, return `422`. A monitor that does not
exist, was deleted, or that the caller cannot read, by itself or
through its project, returns `404`, as does a destination that does not
exist or that the caller cannot read. A caller who can read the monitor
but cannot update it gets `403`.

A request changes nothing and returns `409` when the monitor's
`updated_at` changed after the request read it. A change saved through
this endpoint, the Arize app's monitor editor, or the model's monitor
settings updates `updated_at`.
A request that sends `notification_configs` also returns `409` when the
monitor's destinations changed in that time, and one that sends
`filters`, `model_versions` or `baseline_config` when its filters or
comparison dataset did. A request that returned `409` can be sent
again.

**Valid example**
```json
{
  "name": "Root span latency p95 (production)",
  "threshold": { "type": "MANUAL_SINGLE", "operator": "GREATER_THAN", "value": 2500 },
  "downtime": null
}
```

**Invalid example** (a field fixed at creation, and `null` on a field
that cannot be cleared)
```json
{
  "metric": "COUNT",
  "name": null
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.monitor import Monitor
from arize._generated.api_client.models.update_monitor_request import UpdateMonitorRequest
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
    api_instance = arize._generated.api_client.MonitorsApi(api_client)
    monitor_id = 'TW9uaXRvcjoxMjM=' # str | The unique monitor identifier (base64)
    update_monitor_request = {"name":"Root span latency p95 (production)","threshold":{"type":"MANUAL_SINGLE","operator":"GREATER_THAN","value":2500}} # UpdateMonitorRequest | The monitor fields to change. Omitted fields keep their stored values.

    try:
        # Update a monitor
        api_response = api_instance.update_monitor(monitor_id, update_monitor_request)
        print("The response of MonitorsApi->update_monitor:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling MonitorsApi->update_monitor: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **monitor_id** | **str**| The unique monitor identifier (base64) | 
 **update_monitor_request** | [**UpdateMonitorRequest**](UpdateMonitorRequest.md)| The monitor fields to change. Omitted fields keep their stored values. | 

### Return type

[**Monitor**](Monitor.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a single monitor object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions, the account&#39;s plan doesn&#39;t include this capability, or the account has reached its plan&#39;s limit |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

