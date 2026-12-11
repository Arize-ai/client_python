# arize._generated.api_client.AnnotationQueuesApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**add_annotation_queue_tags**](AnnotationQueuesApi.md#add_annotation_queue_tags) | **POST** /v2/annotation-queues/{annotation_queue_id}/tags | Attach tags to a annotation queue
[**annotate_annotation_queue_record**](AnnotationQueuesApi.md#annotate_annotation_queue_record) | **POST** /v2/annotation-queues/{annotation_queue_id}/records/{annotation_queue_record_id}/annotate | Annotate a record
[**assign_annotation_queue_record**](AnnotationQueuesApi.md#assign_annotation_queue_record) | **POST** /v2/annotation-queues/{annotation_queue_id}/records/{annotation_queue_record_id}/assign | Assign users to a record
[**create_annotation_queue**](AnnotationQueuesApi.md#create_annotation_queue) | **POST** /v2/annotation-queues | Create an annotation queue
[**create_annotation_queue_record**](AnnotationQueuesApi.md#create_annotation_queue_record) | **POST** /v2/annotation-queues/{annotation_queue_id}/records | Create annotation queue records
[**delete_annotation_queue**](AnnotationQueuesApi.md#delete_annotation_queue) | **DELETE** /v2/annotation-queues/{annotation_queue_id} | Delete an annotation queue
[**delete_annotation_queue_record**](AnnotationQueuesApi.md#delete_annotation_queue_record) | **DELETE** /v2/annotation-queues/{annotation_queue_id}/records | Delete annotation queue records
[**get_annotation_queue**](AnnotationQueuesApi.md#get_annotation_queue) | **GET** /v2/annotation-queues/{annotation_queue_id} | Get an annotation queue
[**list_annotation_queue_records**](AnnotationQueuesApi.md#list_annotation_queue_records) | **GET** /v2/annotation-queues/{annotation_queue_id}/records | List annotation queue records
[**list_annotation_queue_tags**](AnnotationQueuesApi.md#list_annotation_queue_tags) | **GET** /v2/annotation-queues/{annotation_queue_id}/tags | List tags on an annotation queue
[**list_annotation_queues**](AnnotationQueuesApi.md#list_annotation_queues) | **GET** /v2/annotation-queues | List annotation queues
[**update_annotation_queue**](AnnotationQueuesApi.md#update_annotation_queue) | **PATCH** /v2/annotation-queues/{annotation_queue_id} | Update an annotation queue


# **add_annotation_queue_tags**
> ListTagsResponse add_annotation_queue_tags(annotation_queue_id, add_tags_request)

Attach tags to a annotation queue

Attach one or more existing tags to a annotation queue.

**Payload Requirements**
- `tag_ids` is required and must contain between 1 and 100 tag IDs.
- Invalid tag IDs, including IDs with invalid signatures, return `422`.
- Every tag must already exist and belong to the same space as the
  annotation queue. A tag from another space returns `422`.
- Attaching a tag that is already attached is idempotent, so the same
  request can be retried safely.
- Unrecognized fields are rejected with `422` rather than ignored.

Returns `200` with the annotation queue's complete tag list, not `201`: attaching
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    add_tags_request = {"tag_ids":["<tag-id-from-list-or-create>"]} # AddTagsRequest | Body containing the IDs of the tags to attach to the resource

    try:
        # Attach tags to a annotation queue
        api_response = api_instance.add_annotation_queue_tags(annotation_queue_id, add_tags_request)
        print("The response of AnnotationQueuesApi->add_annotation_queue_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->add_annotation_queue_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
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

# **annotate_annotation_queue_record**
> AnnotateAnnotationQueueRecordResponse annotate_annotation_queue_record(annotation_queue_id, annotation_queue_record_id, annotate_annotation_queue_record_request)

Annotate a record

Submit annotations for an annotation queue record.

Annotations are upserted into the underlying data source by annotation config name.
Omitted annotation configs are left unchanged.

**Payload Requirements**
- `annotations` must contain at least one entry and at most 500.
- Each annotation `name` must match an annotation config associated with the queue.
- Omit `label`, `score`, or `text` to leave the existing value unchanged. Individual fields cannot be set to null; annotations cannot be removed once written.

**Response**
Returns a snapshot of the fields updated by this operation: the record identity and the submitted annotations only.
Evaluations and user assignments are not included for performance reasons.
Use the list records endpoint to retrieve the full record state.

**Valid example**
```json
{
  "annotations": [
    {"name": "accuracy", "label": "correct", "score": 1.0},
    {"name": "quality", "text": "Well-structured response"}
  ]
}
```

**Invalid example** (annotation name not in queue)
```json
{
  "annotations": [
    {"name": "unknown_config", "label": "good"}
  ]
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.annotate_annotation_queue_record_request import AnnotateAnnotationQueueRecordRequest
from arize._generated.api_client.models.annotate_annotation_queue_record_response import AnnotateAnnotationQueueRecordResponse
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    annotation_queue_record_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue record identifier (base64)
    annotate_annotation_queue_record_request = {"annotations":[{"name":"accuracy","score":0.95}]} # AnnotateAnnotationQueueRecordRequest | Body containing annotations to submit for an annotation queue record

    try:
        # Annotate a record
        api_response = api_instance.annotate_annotation_queue_record(annotation_queue_id, annotation_queue_record_id, annotate_annotation_queue_record_request)
        print("The response of AnnotationQueuesApi->annotate_annotation_queue_record:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->annotate_annotation_queue_record: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
 **annotation_queue_record_id** | **str**| The unique annotation queue record identifier (base64) | 
 **annotate_annotation_queue_record_request** | [**AnnotateAnnotationQueueRecordRequest**](AnnotateAnnotationQueueRecordRequest.md)| Body containing annotations to submit for an annotation queue record | 

### Return type

[**AnnotateAnnotationQueueRecordResponse**](AnnotateAnnotationQueueRecordResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a snapshot of the record fields updated by the annotate operation. Only the submitted annotations are included. Evaluations and user assignments are omitted; use the list records endpoint for the full record state. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **assign_annotation_queue_record**
> AssignAnnotationQueueRecordResponse assign_annotation_queue_record(annotation_queue_id, annotation_queue_record_id, assign_annotation_queue_record_request)

Assign users to a record

Assign users to an annotation queue record.

Fully replaces the current record-level user assignment. Re-assigning a user who has already
completed their annotation resets their completion status to pending.

**Payload Requirements**
- `assigned_user_emails` fully replaces the existing record-level user assignment.
- Pass an empty array to remove all record-level assignments.
- At most 100 emails may be provided per request.
- All emails must resolve to existing users with access to the queue's space.

**Response**
Returns a snapshot of the fields updated by this operation: the record identity and the resulting user assignments only.
Annotations and evaluations are not included for performance reasons.
Use the list records endpoint to retrieve the full record state.

**Valid example**
```json
{
  "assigned_user_emails": ["reviewer@example.com", "annotator@example.com"]
}
```

**Invalid example** (email does not belong to the space)
```json
{
  "assigned_user_emails": ["outsider@other.com"]
}
```

**Invalid example** (exceeds 100-email limit)
```json
{
  "assigned_user_emails": ["user1@example.com", "user2@example.com", "...101 total emails"]
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.assign_annotation_queue_record_request import AssignAnnotationQueueRecordRequest
from arize._generated.api_client.models.assign_annotation_queue_record_response import AssignAnnotationQueueRecordResponse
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    annotation_queue_record_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue record identifier (base64)
    assign_annotation_queue_record_request = {"assigned_user_emails":["reviewer@example.com"]} # AssignAnnotationQueueRecordRequest | Body containing the user assignment for an annotation queue record

    try:
        # Assign users to a record
        api_response = api_instance.assign_annotation_queue_record(annotation_queue_id, annotation_queue_record_id, assign_annotation_queue_record_request)
        print("The response of AnnotationQueuesApi->assign_annotation_queue_record:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->assign_annotation_queue_record: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
 **annotation_queue_record_id** | **str**| The unique annotation queue record identifier (base64) | 
 **assign_annotation_queue_record_request** | [**AssignAnnotationQueueRecordRequest**](AssignAnnotationQueueRecordRequest.md)| Body containing the user assignment for an annotation queue record | 

### Return type

[**AssignAnnotationQueueRecordResponse**](AssignAnnotationQueueRecordResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a snapshot of the record fields updated by the assign operation. Only the resulting user assignments are included. Annotations and evaluations are omitted; use the list records endpoint for the full record state. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **create_annotation_queue**
> AnnotationQueue create_annotation_queue(create_annotation_queue_request)

Create an annotation queue

Create a new annotation queue.

**Payload Requirements**
- The annotation queue name must be unique within the given space (among active queues).
- At least one `annotation_config_id` is required, and all configs must belong to the specified space.
- Do not include system-managed fields on input: `id`, `created_at`, `updated_at`.
- If `assignment_method` is not provided, it defaults to `"all"`.

**Valid example**
```json
{
  "name": "Quality Review Queue",
  "space_id": "spc_xyz789",
  "annotation_config_ids": ["ac_abc123"],
  "annotator_emails": ["reviewer@example.com"],
  "assignment_method": "all"
}
```

**Valid example with records**
```json
{
  "name": "Quality Review Queue",
  "space_id": "spc_xyz789",
  "annotation_config_ids": ["ac_abc123"],
  "annotator_emails": ["reviewer@example.com"],
  "record_sources": [
    {"record_type": "SPAN", "project_id": "prj_abc", "start_time": "2024-01-15T00:00:00Z", "end_time": "2024-01-16T00:00:00Z", "span_ids": ["span_001"]},
    {"record_type": "EXAMPLE", "dataset_id": "ds_xyz", "example_ids": ["ex_001", "ex_002"]}
  ]
}
```

**Invalid example** (missing required annotation_config_ids)
```json
{
  "name": "My Queue",
  "space_id": "spc_xyz789"
}
```


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.annotation_queue import AnnotationQueue
from arize._generated.api_client.models.create_annotation_queue_request import CreateAnnotationQueueRequest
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    create_annotation_queue_request = {"name":"Quality Review Queue","space_id":"spc_xyz789","annotation_config_ids":["ac_abc123"],"annotator_emails":["annotator1@example.com"],"assignment_method":"ALL"} # CreateAnnotationQueueRequest | Body containing annotation queue creation parameters

    try:
        # Create an annotation queue
        api_response = api_instance.create_annotation_queue(create_annotation_queue_request)
        print("The response of AnnotationQueuesApi->create_annotation_queue:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->create_annotation_queue: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **create_annotation_queue_request** | [**CreateAnnotationQueueRequest**](CreateAnnotationQueueRequest.md)| Body containing annotation queue creation parameters | 

### Return type

[**AnnotationQueue**](AnnotationQueue.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**201** | An annotation queue object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **create_annotation_queue_record**
> CreateAnnotationQueueRecordResponse create_annotation_queue_record(annotation_queue_id, add_annotation_queue_records_request)

Create annotation queue records

Add new records from spans, traces, sessions, or dataset examples to an existing annotation queue.

**Payload Requirements**
  - At least one record source is required.
  - At most 2 record sources are allowed per request
  - For project record sources: `start_time` must be before `end_time`, and the range must not exceed 7 days.
  - For dataset record source: all `example_ids` must be non-empty strings.
  - For project record source:
    - span records: all `span_ids` must be non-empty strings.
    - trace records: all `trace_ids` must be non-empty strings.
    - session records: all `session_ids` must be non-empty strings.
  - At most 500 records total may be added in one request.
  - At most 100 session records total may be added in one request.

**Valid example (span record)**
```json
{
  "record_sources": [
    {
      "record_type": "SPAN",
      "project_id": "TW9kZWw6MTIzOmFCY0Q=",
      "start_time": "2026-01-15T00:00:00Z",
      "end_time": "2026-01-16T00:00:00Z",
      "span_ids": ["U3BhbjoxOmFCY0Q="]
    }
  ]
}
```

**Valid example (trace record)**
```json
{
  "record_sources": [
    {
      "record_type": "TRACE",
      "project_id": "TW9kZWw6MTIzOmFCY0Q=",
      "start_time": "2026-01-15T00:00:00Z",
      "end_time": "2026-01-16T00:00:00Z",
      "trace_ids": ["8fe3373f-0da4-4a8e-b57f-5c8878cfb747"]
    }
  ]
}
```

**Valid example (session record)**
```json
{
  "record_sources": [
    {
      "record_type": "SESSION",
      "project_id": "TW9kZWw6MTIzOmFCY0Q=",
      "start_time": "2026-01-15T00:00:00Z",
      "end_time": "2026-01-16T00:00:00Z",
      "session_ids": ["session-123"]
    }
  ]
}
```

**Invalid example** (span record with `start_time` after `end_time`)
```json
{
  "record_sources": [
    {
      "record_type": "SPAN",
      "project_id": "TW9kZWw6MTIzOmFCY0Q=",
      "start_time": "2026-01-20T00:00:00Z",
      "end_time": "2026-01-15T00:00:00Z",
      "span_ids": ["U3BhbjoxOmFCY0Q="]
    }
  ]
}
```

<Note>If no example_ids are provided for a dataset record source, all examples in the dataset will be added to the queue only when the total records from all sources does not exceed 500.</Note>

**Response codes**
- `201 Created`: at least one new record was added to the queue.
- `200 OK`: the request was valid but all record sources were already present
  in the queue — no new records were inserted. The `record_sources` array in
  the response body will be empty.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.add_annotation_queue_records_request import AddAnnotationQueueRecordsRequest
from arize._generated.api_client.models.create_annotation_queue_record_response import CreateAnnotationQueueRecordResponse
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    add_annotation_queue_records_request = {"record_sources":[{"record_type":"SPAN","project_id":"proj_abc123","start_time":"2024-01-15T00:00:00Z","end_time":"2024-01-15T23:59:59Z","span_ids":["span_abc123","span_def456"]}]} # AddAnnotationQueueRecordsRequest | Body containing records to add to an annotation queue

    try:
        # Create annotation queue records
        api_response = api_instance.create_annotation_queue_record(annotation_queue_id, add_annotation_queue_records_request)
        print("The response of AnnotationQueuesApi->create_annotation_queue_record:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->create_annotation_queue_record: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
 **add_annotation_queue_records_request** | [**AddAnnotationQueueRecordsRequest**](AddAnnotationQueueRecordsRequest.md)| Body containing records to add to an annotation queue | 

### Return type

[**CreateAnnotationQueueRecordResponse**](CreateAnnotationQueueRecordResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns the created annotation queue records |  -  |
**201** | Returns the created annotation queue records |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_annotation_queue**
> delete_annotation_queue(annotation_queue_id)

Delete an annotation queue

Delete an annotation queue by its ID. This operation is irreversible.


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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)

    try:
        # Delete an annotation queue
        api_instance.delete_annotation_queue(annotation_queue_id)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->delete_annotation_queue: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 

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
**204** | Annotation queue successfully deleted |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_annotation_queue_record**
> delete_annotation_queue_record(annotation_queue_id, delete_annotation_queue_records_request)

Delete annotation queue records

Delete one or more records from an annotation queue by their IDs.

If one or more record IDs are not found or do not belong to the specified
queue, they are silently ignored. A 204 response does not guarantee that
all provided IDs were deleted.

Returns 404 if the annotation queue specified by `annotation_queue_id` is not found.
Individual missing record IDs do not trigger a 404.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.delete_annotation_queue_records_request import DeleteAnnotationQueueRecordsRequest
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    delete_annotation_queue_records_request = {"record_ids":["aqr_abc123","aqr_def456"]} # DeleteAnnotationQueueRecordsRequest | Body containing the IDs of annotation queue records to delete

    try:
        # Delete annotation queue records
        api_instance.delete_annotation_queue_record(annotation_queue_id, delete_annotation_queue_records_request)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->delete_annotation_queue_record: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
 **delete_annotation_queue_records_request** | [**DeleteAnnotationQueueRecordsRequest**](DeleteAnnotationQueueRecordsRequest.md)| Body containing the IDs of annotation queue records to delete | 

### Return type

void (empty response body)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**204** | Annotation queue records successfully deleted |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **get_annotation_queue**
> AnnotationQueue get_annotation_queue(annotation_queue_id)

Get an annotation queue

Get an annotation queue object by its ID.

This includes the annotation queue's annotation configs, which define the
structure of annotations that can be created in this queue.

This endpoint does not include queue records or annotation progress. To
manage records in a queue, use the Annotation Queue Items endpoints.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.annotation_queue import AnnotationQueue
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)

    try:
        # Get an annotation queue
        api_response = api_instance.get_annotation_queue(annotation_queue_id)
        print("The response of AnnotationQueuesApi->get_annotation_queue:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->get_annotation_queue: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 

### Return type

[**AnnotationQueue**](AnnotationQueue.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An annotation queue object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_annotation_queue_records**
> ListAnnotationQueueRecordsResponse list_annotation_queue_records(annotation_queue_id, cursor=cursor, limit=limit)

List annotation queue records

List the records in an annotation queue with their data and annotations.

Each record includes:
- The record's data as flat key-value pairs
- Any annotations that have been added to the record
- The users assigned to annotate the record and their completion status
- The record's granularity, applicable when the source type is spans

**Pagination**:
- Response includes `pagination` with `has_more` and `next_cursor`.
- Use cursor-based pagination by passing the returned `next_cursor`
value as the `cursor` query parameter in subsequent requests.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_annotation_queue_records_response import ListAnnotationQueueRecordsResponse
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 500. (optional) (default to 50)

    try:
        # List annotation queue records
        api_response = api_instance.list_annotation_queue_records(annotation_queue_id, cursor=cursor, limit=limit)
        print("The response of AnnotationQueuesApi->list_annotation_queue_records:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->list_annotation_queue_records: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 500. | [optional] [default to 50]

### Return type

[**ListAnnotationQueueRecordsResponse**](ListAnnotationQueueRecordsResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of annotation queue record objects |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_annotation_queue_tags**
> ListTagsResponse list_annotation_queue_tags(annotation_queue_id)

List tags on an annotation queue

List the tags attached to an annotation queue.

Tags are shared within the space, so the same tag may appear on many
resources. An annotation queue with no tags returns an empty list rather than a
404.

Requires read access to the annotation queue. A caller who cannot read it receives
`404`, identical to the response for an annotation queue that does not exist.

Also requires permission to read tags on the annotation queue. A caller who can read the
annotation queue but lacks that permission receives `403`.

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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)

    try:
        # List tags on an annotation queue
        api_response = api_instance.list_annotation_queue_tags(annotation_queue_id)
        print("The response of AnnotationQueuesApi->list_annotation_queue_tags:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->list_annotation_queue_tags: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 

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

# **list_annotation_queues**
> ListAnnotationQueuesResponse list_annotation_queues(space_id=space_id, space_name=space_name, name=name, limit=limit, cursor=cursor)

List annotation queues

List annotation queues the user has access to.


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_annotation_queues_response import ListAnnotationQueuesResponse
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    space_id = 'U3BhY2U6MTIzNDU=' # str | Filter search results to a particular space ID (optional)
    space_name = 'my-space' # str | Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  (optional)
    name = 'production' # str | Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, `name=prod` matches \"production\", \"my-prod-dataset\", etc. If omitted, no name filtering is applied and all resources are returned.  (optional)
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 100. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List annotation queues
        api_response = api_instance.list_annotation_queues(space_id=space_id, space_name=space_name, name=name, limit=limit, cursor=cursor)
        print("The response of AnnotationQueuesApi->list_annotation_queues:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->list_annotation_queues: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **space_id** | **str**| Filter search results to a particular space ID | [optional] 
 **space_name** | **str**| Case-insensitive substring filter on the space name. Narrows results to resources in spaces whose name contains the given string. If omitted, no space name filtering is applied and all resources are returned.  | [optional] 
 **name** | **str**| Case-insensitive substring filter on the resource name. Returns only resources whose name contains the given string. For example, &#x60;name&#x3D;prod&#x60; matches \&quot;production\&quot;, \&quot;my-prod-dataset\&quot;, etc. If omitted, no name filtering is applied and all resources are returned.  | [optional] 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 100. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListAnnotationQueuesResponse**](ListAnnotationQueuesResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: Not defined
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of annotation queue objects |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **update_annotation_queue**
> AnnotationQueue update_annotation_queue(annotation_queue_id, update_annotation_queue_request)

Update an annotation queue

Update an annotation queue by its ID. At least one field must be provided.

**Payload Requirements**
- At least one of `name`, `instructions`, `annotation_config_ids`, or `annotator_emails` must be provided
- `name` must be unique within the space (409 Conflict if duplicate)
- `annotation_config_ids` replaces all existing config associations; all configs must belong to the same space as the queue
- `annotator_emails` replaces all existing user assignments; all users must have active accounts

**Valid example**
```json
{
  "name": "Updated Review Queue",
  "annotation_config_ids": ["QW5ub3RhdGlvbkNvbmZpZzoxOmFCY0Q=", "QW5ub3RhdGlvbkNvbmZpZzoyOmFCY0Q="],
  "annotator_emails": ["reviewer@example.com"]
}
```

**Invalid example** (empty body — no fields provided)
```json
{}
```


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.annotation_queue import AnnotationQueue
from arize._generated.api_client.models.update_annotation_queue_request import UpdateAnnotationQueueRequest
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
    api_instance = arize._generated.api_client.AnnotationQueuesApi(api_client)
    annotation_queue_id = 'QW5ub3RhdGlvblF1ZXVlOjEyMzQ1' # str | The unique annotation queue identifier (base64)
    update_annotation_queue_request = {"name":"Updated Queue Name","instructions":"Review each response for accuracy and helpfulness","annotation_config_ids":["ac_abc123"],"annotator_emails":["reviewer@example.com"]} # UpdateAnnotationQueueRequest | Body containing annotation queue update parameters. At least one field must be provided.

    try:
        # Update an annotation queue
        api_response = api_instance.update_annotation_queue(annotation_queue_id, update_annotation_queue_request)
        print("The response of AnnotationQueuesApi->update_annotation_queue:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling AnnotationQueuesApi->update_annotation_queue: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotation_queue_id** | **str**| The unique annotation queue identifier (base64) | 
 **update_annotation_queue_request** | [**UpdateAnnotationQueueRequest**](UpdateAnnotationQueueRequest.md)| Body containing annotation queue update parameters. At least one field must be provided. | 

### Return type

[**AnnotationQueue**](AnnotationQueue.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | An annotation queue object |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**409** | Resource conflict |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

