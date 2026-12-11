# SpaceUser

A user with access to a space and the roles that grant that access. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**id** | **str** | The unique identifier of the user | 
**name** | **str** | Display name of the user | 
**email** | **str** | An email address | 
**created_at** | **datetime** | Timestamp for when the user was created | 
**roles** | [**List[RoleLineageEntry]**](RoleLineageEntry.md) | Role assignments that grant access to this space, ordered by scope from space to organization to account. The resource type identifies the scope of each assignment. Access can be inherited from roles assigned at the organization or account level.  | 
**user_type** | [**UserType**](UserType.md) | Whether this is a human user or a bot (service account) user. | 
**status** | [**UserStatus**](UserStatus.md) |  | 

## Example

```python
from arize._generated.api_client.models.space_user import SpaceUser

# TODO update the JSON string below
json = "{}"
# create an instance of SpaceUser from a JSON string
space_user_instance = SpaceUser.from_json(json)
# print the JSON string representation of the object
print(SpaceUser.to_json())

# convert the object into a dict
space_user_dict = space_user_instance.to_dict()
# create an instance of SpaceUser from a dict
space_user_from_dict = SpaceUser.from_dict(space_user_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


