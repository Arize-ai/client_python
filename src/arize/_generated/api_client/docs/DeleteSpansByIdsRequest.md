# DeleteSpansByIdsRequest


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**delete_by** | **str** | Must be &#x60;\&quot;SPAN_IDS\&quot;&#x60;. | 
**project_id** | **str** | The project ID containing the spans to delete | 
**span_ids** | **List[str]** | List of span IDs to delete (maximum 5000) | 

## Example

```python
from arize._generated.api_client.models.delete_spans_by_ids_request import DeleteSpansByIdsRequest

# TODO update the JSON string below
json = "{}"
# create an instance of DeleteSpansByIdsRequest from a JSON string
delete_spans_by_ids_request_instance = DeleteSpansByIdsRequest.from_json(json)
# print the JSON string representation of the object
print(DeleteSpansByIdsRequest.to_json())

# convert the object into a dict
delete_spans_by_ids_request_dict = delete_spans_by_ids_request_instance.to_dict()
# create an instance of DeleteSpansByIdsRequest from a dict
delete_spans_by_ids_request_from_dict = DeleteSpansByIdsRequest.from_dict(delete_spans_by_ids_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


