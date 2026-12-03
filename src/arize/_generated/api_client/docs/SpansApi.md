# arize._generated.api_client.SpansApi

All URIs are relative to *https://api.arize.com*

Method | HTTP request | Description
------------- | ------------- | -------------
[**annotate_spans**](SpansApi.md#annotate_spans) | **POST** /v2/spans/annotate | Annotate a batch of project spans
[**delete_spans**](SpansApi.md#delete_spans) | **DELETE** /v2/spans | Delete spans
[**list_spans**](SpansApi.md#list_spans) | **POST** /v2/spans | List spans


# **annotate_spans**
> annotate_spans(annotate_spans_request)

Annotate a batch of project spans

Write human annotations to a batch of spans in a project.

**Idempotency**: Writes use upsert semantics — submitting the same annotation
config name for the same span overwrites the previous value. Retrying on
network failure will not create duplicates.

**202 Accepted**: The annotations have been accepted and will be written.
Visibility in read queries may lag by a short interval.

**Partial failure**: Writes are grouped by calendar day and processed
sequentially. A non-2xx response means the request failed during the write
phase — annotations for earlier calendar-day buckets may already be saved
while later ones are not. It is safe to retry the full request;
re-submitting a record that was already saved will overwrite it with the
same value (no duplicates).

**Payload Requirements**
- `project_id` is required and must identify a project the caller has span annotation access to.
- `annotations` is a list of per-span annotation inputs. Each entry identifies
  one span by its `record_id` and provides one or more annotation values.
- Each `record_id` must be unique within the request (duplicates return 400).
- Each record's `values` list must not contain duplicate annotation config names (returns 400).
- `granularity` selects what `record_id` identifies: `SPAN` (a span ID, the
  default), `TRACE` (a trace's root span ID), or `SESSION` (a session ID).
  For SESSION, the annotation is written to the root span of the session's
  earliest trace found within the lookup window.
- `start_time` / `end_time` constrain the time range for span lookup.
  If omitted, `start_time` defaults to 31 days before `end_time` (7 days
  for SESSION granularity) and `end_time` to now. Both `start_time` and
  `end_time` may not be in the future. For SPAN/TRACE the window may not
  exceed 31 days; for SESSION it may not exceed 7 days. If ANY span
  cannot be located within the given range, the entire request is
  rejected with 404 and no annotations are written (all-or-nothing
  pre-validation). Only after all spans are confirmed does the write
  phase begin.
- Annotation names must match existing annotation configs in the project's space.
- Up to 1000 records may be annotated per request for SPAN/TRACE granularity;
  up to 100 records per request for SESSION granularity.

**Valid example**
```json
{
  "project_id": "proj_abc123",
  "annotations": [
    {"record_id": "span_abc", "values": [{"name": "relevance", "label": "good", "score": 1.0}]}
  ]
}
```

**Valid example** (session granularity)
```json
{
  "project_id": "proj_abc123",
  "granularity": "SESSION",
  "annotations": [
    {"record_id": "session_abc", "values": [{"name": "quality", "label": "good", "score": 1.0}]}
  ]
}
```

**Invalid example** (annotation name not found in space)
```json
{
  "project_id": "proj_abc123",
  "annotations": [
    {"record_id": "span_abc", "values": [{"name": "nonexistent_config"}]}
  ]
}
```

**Invalid example** (time window exceeds 31 days)
```json
{
  "project_id": "proj_abc123",
  "start_time": "2025-01-01T00:00:00Z",
  "end_time": "2025-03-01T00:00:00Z",
  "annotations": [
    {"record_id": "span_abc", "values": [{"name": "relevance", "label": "good"}]}
  ]
}
```

**Invalid example** (session time window exceeds 7 days)
```json
{
  "project_id": "proj_abc123",
  "granularity": "SESSION",
  "start_time": "2025-01-01T00:00:00Z",
  "end_time": "2025-01-15T00:00:00Z",
  "annotations": [
    {"record_id": "session_abc", "values": [{"name": "quality", "label": "good"}]}
  ]
}
```

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.annotate_spans_request import AnnotateSpansRequest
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
    api_instance = arize._generated.api_client.SpansApi(api_client)
    annotate_spans_request = {"project_id":"proj_abc123","start_time":"2024-01-01T00:00:00Z","end_time":"2024-01-08T00:00:00Z","annotations":[{"record_id":"span_abc","values":[{"name":"relevance","label":"good","score":0.9}]}]} # AnnotateSpansRequest | Body containing span annotation batch

    try:
        # Annotate a batch of project spans
        api_instance.annotate_spans(annotate_spans_request)
    except Exception as e:
        print("Exception when calling SpansApi->annotate_spans: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **annotate_spans_request** | [**AnnotateSpansRequest**](AnnotateSpansRequest.md)| Body containing span annotation batch | 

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
**202** | Annotations accepted. Writes are idempotent; retry on failure is safe. |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **delete_spans**
> DeleteSpansResponse delete_spans(delete_spans_request)

Delete spans

Permanently deletes spans by their span IDs. This operation is irreversible.

Accepts between 1 and 5000 span IDs per request. Only spans within the
searched time window are considered; spans outside that window are not affected.

The optional `start_time` and `end_time` fields scope the search to a
specific time window. Each bound is independent: omitting `start_time`
defaults to two years ago; omitting `end_time` defaults to now. You may
provide either or both. Providing them when the approximate timestamp of
the target spans is known significantly reduces the amount of span data
the server must search.

If the search covers too much span data, the server can return `422`
before any deletes start. Use a narrower time range and try again.

A `200 OK` response always includes:
- `completed` — `true` if the operation finished and no retry is needed;
  `false` if the operation could not fully complete.
- `deleted_span_ids` — span IDs confirmed deleted in this request.
- `not_deleted_span_ids` — requested IDs without a confirmed deletion. If
  `completed` is `false`, some spans may already have been deleted.

The delete operation is idempotent — re-submitting already-deleted IDs is safe.
If `completed` is `false` or a timeout returns `503` or `502`, some spans
may already have been deleted. If you know when the spans started, retry
with narrower time ranges. You can also try fewer span IDs per request. To finish the
original delete, cover all original IDs and the original time range
across the smaller requests.

  <Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.delete_spans_request import DeleteSpansRequest
from arize._generated.api_client.models.delete_spans_response import DeleteSpansResponse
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
    api_instance = arize._generated.api_client.SpansApi(api_client)
    delete_spans_request = {"project_id":"UHJvamVjdDox","span_ids":["a1b2c3d4e5f6a7b8","f8e7d6c5b4a39281"]} # DeleteSpansRequest | Body containing span IDs to delete

    try:
        # Delete spans
        api_response = api_instance.delete_spans(delete_spans_request)
        print("The response of SpansApi->delete_spans:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling SpansApi->delete_spans: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **delete_spans_request** | [**DeleteSpansRequest**](DeleteSpansRequest.md)| Body containing span IDs to delete | 

### Return type

[**DeleteSpansResponse**](DeleteSpansResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Spans deleted. The response body always includes: - &#x60;completed&#x60;: whether all requested spans were fully processed. This endpoint is idempotent — retries are safe. - &#x60;deleted_span_ids&#x60;: IDs of spans confirmed deleted. - &#x60;not_deleted_span_ids&#x60;: IDs of spans not deleted — either not found, or not yet processed when &#x60;completed&#x60; is &#x60;false&#x60;.  |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |
**503** | The server could not finish the request. It may have deleted some spans. Retrying the original request is safe because the delete is idempotent.  |  -  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

# **list_spans**
> ListSpansResponse list_spans(list_spans_request, limit=limit, cursor=cursor)

List spans

Returns a paginated list of spans.

Spans are ordered by `start_time` from newest to oldest. Trace and span
identifiers give spans with the same start time a stable order. Start and
end time bounds are inclusive.

Use the returned cursor with the same project, filter, column selection,
and time window. You can change the page limit. If the server rejects a
cursor after an endpoint update, restart the page walk without it.

Adjacent inclusive polling windows overlap at their boundary. Remove
duplicate trace and span identifier pairs. Use an overlap between polling
windows to include data that arrives late. Cursor pagination keeps one
time window fixed, but it is not a snapshot of changing data.

**Spans that arrive long after they started**

`start_time` is the time your application recorded for the span. Arize
also stores the time it received the span. This endpoint searches
received-time storage for a few hours on either side of the `start_time`
range you ask for, which is how the Arize UI reads the same data.

A span that reached Arize much later than it started can therefore fall
outside that search. Backfilled or replayed traces are the common case.
Widen `start_time` and `end_time` to cover when the data was sent, not
only when it was recorded, and those spans come back.

<Note>This endpoint is in beta, read more [here](https://arize.com/docs/ax/rest-reference#api-version-stages).</Note>


### Example

* Bearer (<api-key>) Authentication (bearerAuth):

```python
import arize._generated.api_client
from arize._generated.api_client.models.list_spans_request import ListSpansRequest
from arize._generated.api_client.models.list_spans_response import ListSpansResponse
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
    api_instance = arize._generated.api_client.SpansApi(api_client)
    list_spans_request = {"project_id":"my-project","start_time":"2024-01-01T00:00:00Z","end_time":"2024-01-02T00:00:00Z","filter":"status_code = 'ERROR'"} # ListSpansRequest | Body containing span query parameters
    limit = 50 # int | Maximum items to return. Defaults to 50 if omitted; maximum is 500. (optional) (default to 50)
    cursor = 'cursor_example' # str | Opaque pagination cursor returned from a previous response (`pagination.next_cursor`). Treat it as an unreadable token; do not attempt to parse or construct it.  (optional)

    try:
        # List spans
        api_response = api_instance.list_spans(list_spans_request, limit=limit, cursor=cursor)
        print("The response of SpansApi->list_spans:\n")
        pprint(api_response)
    except Exception as e:
        print("Exception when calling SpansApi->list_spans: %s\n" % e)
```



### Parameters


Name | Type | Description  | Notes
------------- | ------------- | ------------- | -------------
 **list_spans_request** | [**ListSpansRequest**](ListSpansRequest.md)| Body containing span query parameters | 
 **limit** | **int**| Maximum items to return. Defaults to 50 if omitted; maximum is 500. | [optional] [default to 50]
 **cursor** | **str**| Opaque pagination cursor returned from a previous response (&#x60;pagination.next_cursor&#x60;). Treat it as an unreadable token; do not attempt to parse or construct it.  | [optional] 

### Return type

[**ListSpansResponse**](ListSpansResponse.md)

### Authorization

[bearerAuth](../README.md#bearerAuth)

### HTTP request headers

 - **Content-Type**: application/json
 - **Accept**: application/json, application/problem+json

### HTTP response details

| Status code | Description | Response headers |
|-------------|-------------|------------------|
**200** | Returns a list of spans |  -  |
**400** | Invalid request |  -  |
**401** | Authentication is required |  -  |
**403** | Insufficient permissions to access this resource |  -  |
**404** | Not found |  -  |
**422** | Unprocessable entity |  -  |
**429** | Rate limit exceeded |  * Retry-After - When throttled (429), how long to wait before retrying. Value is either a delta-seconds integer.  <br>  |

[[Back to top]](#) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to Model list]](../README.md#documentation-for-models) [[Back to README]](../README.md)

