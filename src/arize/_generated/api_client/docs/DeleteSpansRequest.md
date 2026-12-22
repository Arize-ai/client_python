# DeleteSpansRequest

Deletes spans in the project, selected by `delete_by`: - `SPAN_IDS`: by span ID. - `TIME_RANGE`: every span Arize received within whole UTC days. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**delete_by** | **str** | Must be &#x60;\&quot;TIME_RANGE\&quot;&#x60;. | 
**project_id** | **str** | The project ID containing the spans to delete | 
**span_ids** | **List[str]** | List of span IDs to delete (maximum 5000) | 
**start_time** | **datetime** | First day to delete (inclusive), e.g. &#x60;2026-01-01T00:00:00Z&#x60;. Must be midnight UTC: only whole UTC days can be deleted for now. Deleting from a specific time is coming soon.  | 
**end_time** | **datetime** | The day after the last day to delete (exclusive): &#x60;2026-01-03T00:00:00Z&#x60; deletes through the end of January 2. Must be midnight UTC, after &#x60;start_time&#x60;, and at least 7 days ago. Delete more recent spans by span ID.  | 

## Example

```python
from arize._generated.api_client.models.delete_spans_request import DeleteSpansRequest

# TODO update the JSON string below
json = "{}"
# create an instance of DeleteSpansRequest from a JSON string
delete_spans_request_instance = DeleteSpansRequest.from_json(json)
# print the JSON string representation of the object
print(DeleteSpansRequest.to_json())

# convert the object into a dict
delete_spans_request_dict = delete_spans_request_instance.to_dict()
# create an instance of DeleteSpansRequest from a dict
delete_spans_request_from_dict = DeleteSpansRequest.from_dict(delete_spans_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


