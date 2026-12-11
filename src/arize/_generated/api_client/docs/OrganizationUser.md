# OrganizationUser

A user with access to the organization or an invitation to join it.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**id** | **str** | A universally unique identifier (base64-encoded opaque string). | 
**name** | **str** | Display name of the user. | 
**email** | **str** | An email address | 
**created_at** | **datetime** | Timestamp when the user was created. | 
**user_type** | [**UserType**](UserType.md) |  | 
**status** | [**UserStatus**](UserStatus.md) |  | 
**roles** | [**List[RoleLineageEntry]**](RoleLineageEntry.md) | Assigned or invited roles, ordered from organization to account. | 

## Example

```python
from arize._generated.api_client.models.organization_user import OrganizationUser

# TODO update the JSON string below
json = "{}"
# create an instance of OrganizationUser from a JSON string
organization_user_instance = OrganizationUser.from_json(json)
# print the JSON string representation of the object
print(OrganizationUser.to_json())

# convert the object into a dict
organization_user_dict = organization_user_instance.to_dict()
# create an instance of OrganizationUser from a dict
organization_user_from_dict = OrganizationUser.from_dict(organization_user_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


