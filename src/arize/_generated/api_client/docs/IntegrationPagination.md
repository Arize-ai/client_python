# IntegrationPagination

Cursor-based pagination for integrations.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**has_more** | **bool** | Whether another page is available. | 
**next_cursor** | **str** | Opaque cursor for the next page, or null on the last page. | 

## Example

```python
from arize._generated.api_client.models.integration_pagination import IntegrationPagination

# TODO update the JSON string below
json = "{}"
# create an instance of IntegrationPagination from a JSON string
integration_pagination_instance = IntegrationPagination.from_json(json)
# print the JSON string representation of the object
print(IntegrationPagination.to_json())

# convert the object into a dict
integration_pagination_dict = integration_pagination_instance.to_dict()
# create an instance of IntegrationPagination from a dict
integration_pagination_from_dict = IntegrationPagination.from_dict(integration_pagination_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


