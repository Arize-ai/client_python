# ListSpaceUsersResponse


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**users** | [**List[SpaceUser]**](SpaceUser.md) | A list of space users | 
**pagination** | [**PaginationMetadata**](PaginationMetadata.md) |  | 

## Example

```python
from arize._generated.api_client.models.list_space_users_response import ListSpaceUsersResponse

# TODO update the JSON string below
json = "{}"
# create an instance of ListSpaceUsersResponse from a JSON string
list_space_users_response_instance = ListSpaceUsersResponse.from_json(json)
# print the JSON string representation of the object
print(ListSpaceUsersResponse.to_json())

# convert the object into a dict
list_space_users_response_dict = list_space_users_response_instance.to_dict()
# create an instance of ListSpaceUsersResponse from a dict
list_space_users_response_from_dict = ListSpaceUsersResponse.from_dict(list_space_users_response_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


