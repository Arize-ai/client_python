# RoleLineageEntry

A single role in a user's access lineage chain. Discriminated by `type`: - `PREDEFINED`: a built-in role (`ADMIN`, `MEMBER`, `MEMBER_UI_ONLY`, `READ_ONLY`, `ANNOTATOR`) - `CUSTOM`: a custom RBAC role identified by ID The `resource_type` field indicates at which hierarchy level the role is assigned. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Discriminator identifying this as a predefined role entry. Always &#x60;PREDEFINED&#x60;. | 
**name** | **str** | Human-readable name of the custom role. | 
**resource_type** | [**RoleResourceType**](RoleResourceType.md) |  | 
**id** | **str** | The unique identifier of the custom RBAC role. | 

## Example

```python
from arize._generated.api_client.models.role_lineage_entry import RoleLineageEntry

# TODO update the JSON string below
json = "{}"
# create an instance of RoleLineageEntry from a JSON string
role_lineage_entry_instance = RoleLineageEntry.from_json(json)
# print the JSON string representation of the object
print(RoleLineageEntry.to_json())

# convert the object into a dict
role_lineage_entry_dict = role_lineage_entry_instance.to_dict()
# create an instance of RoleLineageEntry from a dict
role_lineage_entry_from_dict = RoleLineageEntry.from_dict(role_lineage_entry_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


