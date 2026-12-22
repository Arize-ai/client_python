# DeletedSpanInterval

A range of whole UTC days whose spans were deleted.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**start_time** | **datetime** | Start of the first deleted day, 00:00:00 UTC (inclusive). | 
**end_time** | **datetime** | Start of the day after the last deleted day, 00:00:00 UTC (exclusive). | 

## Example

```python
from arize._generated.api_client.models.deleted_span_interval import DeletedSpanInterval

# TODO update the JSON string below
json = "{}"
# create an instance of DeletedSpanInterval from a JSON string
deleted_span_interval_instance = DeletedSpanInterval.from_json(json)
# print the JSON string representation of the object
print(DeletedSpanInterval.to_json())

# convert the object into a dict
deleted_span_interval_dict = deleted_span_interval_instance.to_dict()
# create an instance of DeletedSpanInterval from a dict
deleted_span_interval_from_dict = DeletedSpanInterval.from_dict(deleted_span_interval_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


