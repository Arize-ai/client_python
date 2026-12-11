# ListOrganizationUsersResponse


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**users** | [**List[OrganizationUser]**](OrganizationUser.md) | Users with access to the organization or invitations to join it. | 
**pagination** | [**PaginationMetadata**](PaginationMetadata.md) |  | 

## Example

```python
from arize._generated.api_client.models.list_organization_users_response import ListOrganizationUsersResponse

# TODO update the JSON string below
json = "{}"
# create an instance of ListOrganizationUsersResponse from a JSON string
list_organization_users_response_instance = ListOrganizationUsersResponse.from_json(json)
# print the JSON string representation of the object
print(ListOrganizationUsersResponse.to_json())

# convert the object into a dict
list_organization_users_response_dict = list_organization_users_response_instance.to_dict()
# create an instance of ListOrganizationUsersResponse from a dict
list_organization_users_response_from_dict = ListOrganizationUsersResponse.from_dict(list_organization_users_response_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


