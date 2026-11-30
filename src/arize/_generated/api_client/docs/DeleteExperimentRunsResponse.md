# DeleteExperimentRunsResponse


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**completed** | **bool** | True when all requested runs are absent and experiment updates have completed. | 
**deleted_run_ids** | **List[str]** | Requested IDs confirmed removed or already absent after experiment updates completed, in request order. | 
**not_deleted_run_ids** | **List[str]** | Requested IDs whose processing is incomplete, including IDs awaiting experiment updates, in request order. | 

## Example

```python
from arize._generated.api_client.models.delete_experiment_runs_response import DeleteExperimentRunsResponse

# TODO update the JSON string below
json = "{}"
# create an instance of DeleteExperimentRunsResponse from a JSON string
delete_experiment_runs_response_instance = DeleteExperimentRunsResponse.from_json(json)
# print the JSON string representation of the object
print(DeleteExperimentRunsResponse.to_json())

# convert the object into a dict
delete_experiment_runs_response_dict = delete_experiment_runs_response_instance.to_dict()
# create an instance of DeleteExperimentRunsResponse from a dict
delete_experiment_runs_response_from_dict = DeleteExperimentRunsResponse.from_dict(delete_experiment_runs_response_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


