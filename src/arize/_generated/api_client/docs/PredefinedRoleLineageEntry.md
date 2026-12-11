# PredefinedRoleLineageEntry

A predefined role at a specific level of the resource hierarchy.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**type** | **str** | Discriminator identifying this as a predefined role entry. Always &#x60;PREDEFINED&#x60;. | 
**name** | [**PredefinedRoleLineageEntryName**](PredefinedRoleLineageEntryName.md) |  | 
**resource_type** | [**RoleResourceType**](RoleResourceType.md) |  | 

## Example

```python
from arize._generated.api_client.models.predefined_role_lineage_entry import PredefinedRoleLineageEntry

# TODO update the JSON string below
json = "{}"
# create an instance of PredefinedRoleLineageEntry from a JSON string
predefined_role_lineage_entry_instance = PredefinedRoleLineageEntry.from_json(json)
# print the JSON string representation of the object
print(PredefinedRoleLineageEntry.to_json())

# convert the object into a dict
predefined_role_lineage_entry_dict = predefined_role_lineage_entry_instance.to_dict()
# create an instance of PredefinedRoleLineageEntry from a dict
predefined_role_lineage_entry_from_dict = PredefinedRoleLineageEntry.from_dict(predefined_role_lineage_entry_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


