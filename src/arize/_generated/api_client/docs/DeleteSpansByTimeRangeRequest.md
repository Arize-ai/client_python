# DeleteSpansByTimeRangeRequest


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**delete_by** | **str** | Must be &#x60;\&quot;TIME_RANGE\&quot;&#x60;. | 
**project_id** | **str** | The project ID containing the spans to delete | 
**start_time** | **datetime** | First day to delete (inclusive), e.g. &#x60;2026-01-01T00:00:00Z&#x60;. Must be midnight UTC: only whole UTC days can be deleted for now. Deleting from a specific time is coming soon.  | 
**end_time** | **datetime** | The day after the last day to delete (exclusive): &#x60;2026-01-03T00:00:00Z&#x60; deletes through the end of January 2. Must be midnight UTC, after &#x60;start_time&#x60;, and at least 7 days ago. Delete more recent spans by span ID.  | 

## Example

```python
from arize._generated.api_client.models.delete_spans_by_time_range_request import DeleteSpansByTimeRangeRequest

# TODO update the JSON string below
json = "{}"
# create an instance of DeleteSpansByTimeRangeRequest from a JSON string
delete_spans_by_time_range_request_instance = DeleteSpansByTimeRangeRequest.from_json(json)
# print the JSON string representation of the object
print(DeleteSpansByTimeRangeRequest.to_json())

# convert the object into a dict
delete_spans_by_time_range_request_dict = delete_spans_by_time_range_request_instance.to_dict()
# create an instance of DeleteSpansByTimeRangeRequest from a dict
delete_spans_by_time_range_request_from_dict = DeleteSpansByTimeRangeRequest.from_dict(delete_spans_by_time_range_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


