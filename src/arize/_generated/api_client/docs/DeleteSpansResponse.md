# DeleteSpansResponse

Result of a DELETE /v2/spans request.  `deleted_span_ids` lists every span ID confirmed deleted. `not_deleted_span_ids` lists every requested span ID without a confirmed deletion.  `completed` indicates whether the server fully processed all data for the request — **not** whether all spans were found and deleted. A span may appear in `not_deleted_span_ids` even when `completed` is `true` if it was not found in the system (never ingested or already deleted).  When `completed` is `true`, every requested ID appears in exactly one of `deleted_span_ids` or `not_deleted_span_ids`. No retry is needed.  When `completed` is `false`, the server could not fully process all data. Some spans may already have been deleted. The delete is idempotent. If you know when the spans started, retry with narrower time ranges. You can also try fewer IDs per request. To finish the original delete, cover all original IDs and the original time range across the smaller requests. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**completed** | **bool** | &#x60;true&#x60; when the server fully processed all data for the request — both lists are complete and no retry is needed. &#x60;false&#x60; when processing could not fully complete and you need to retry. Note: &#x60;completed&#x60; reflects whether all data was processed, not whether all requested spans existed.  | 
**deleted_span_ids** | **List[str]** | Span IDs confirmed deleted in this request. | 
**not_deleted_span_ids** | **List[str]** | Requested span IDs without a confirmed deletion. If &#x60;completed&#x60; is &#x60;true&#x60;, these IDs were not found. If &#x60;completed&#x60; is &#x60;false&#x60;, some of these spans may already have been deleted.  | 

## Example

```python
from arize._generated.api_client.models.delete_spans_response import DeleteSpansResponse

# TODO update the JSON string below
json = "{}"
# create an instance of DeleteSpansResponse from a JSON string
delete_spans_response_instance = DeleteSpansResponse.from_json(json)
# print the JSON string representation of the object
print(DeleteSpansResponse.to_json())

# convert the object into a dict
delete_spans_response_dict = delete_spans_response_instance.to_dict()
# create an instance of DeleteSpansResponse from a dict
delete_spans_response_from_dict = DeleteSpansResponse.from_dict(delete_spans_response_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


