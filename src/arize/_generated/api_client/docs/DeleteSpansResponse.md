# DeleteSpansResponse

Result of a DELETE /v2/spans request. Which fields are set depends on `delete_by`.  **`SPAN_IDS`**: when `completed` is `true`, each requested ID appears in exactly one list: - `deleted_span_ids`: deleted. - `queued_for_deletion_span_ids`: older spans that a daily background run will   delete. - `not_deleted_span_ids`: not found (never ingested or already deleted).  When `completed` is `false`, the server could not process every ID, and some spans may already be deleted. Retry the same request, or split the IDs across smaller requests.  **`TIME_RANGE`**: deletes whole UTC days. The response has `completed: true` and the deleted range in `deleted_intervals`. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**completed** | **bool** | Whether the server processed every requested span ID. &#x60;true&#x60; does not mean every span was found.  | 
**deleted_span_ids** | **List[str]** | Span IDs confirmed deleted in this request. | 
**not_deleted_span_ids** | **List[str]** | Requested span IDs without a confirmed deletion. If &#x60;completed&#x60; is &#x60;true&#x60;, these IDs were not found. If &#x60;completed&#x60; is &#x60;false&#x60;, some of these spans may already have been deleted.  | 
**queued_for_deletion_span_ids** | **List[str]** | Span IDs already queued for deletion. A daily background run deletes them. Retrying does not speed this up. Always present, possibly empty, for &#x60;SPAN_IDS&#x60; requests; omitted for &#x60;TIME_RANGE&#x60; requests.  | [optional] 
**deleted_intervals** | [**List[DeletedSpanInterval]**](DeletedSpanInterval.md) | The range deleted by a &#x60;TIME_RANGE&#x60; request, as one entry from &#x60;start_time&#x60; to &#x60;end_time&#x60;. Omitted for &#x60;SPAN_IDS&#x60; requests.  | [optional] 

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


