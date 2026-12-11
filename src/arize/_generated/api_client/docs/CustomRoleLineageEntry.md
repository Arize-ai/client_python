# CustomRoleLineageEntry

A custom RBAC role at a specific level of the resource hierarchy.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Discriminator identifying this as a custom role entry. Always &#x60;CUSTOM&#x60;. | 
**id** | **str** | The unique identifier of the custom RBAC role. | 
**name** | **str** | Human-readable name of the custom role. | 
**resource_type** | [**RoleResourceType**](RoleResourceType.md) |  | 

## Example

```python
from arize._generated.api_client.models.custom_role_lineage_entry import CustomRoleLineageEntry

# TODO update the JSON string below
json = "{}"
# create an instance of CustomRoleLineageEntry from a JSON string
custom_role_lineage_entry_instance = CustomRoleLineageEntry.from_json(json)
# print the JSON string representation of the object
print(CustomRoleLineageEntry.to_json())

# convert the object into a dict
custom_role_lineage_entry_dict = custom_role_lineage_entry_instance.to_dict()
# create an instance of CustomRoleLineageEntry from a dict
custom_role_lineage_entry_from_dict = CustomRoleLineageEntry.from_dict(custom_role_lineage_entry_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


