# DeleteExperimentRunsRequest


## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**run_ids** | **List[str]** | Experiment run IDs to delete. | 

## Example

```python
from arize._generated.api_client.models.delete_experiment_runs_request import DeleteExperimentRunsRequest

# TODO update the JSON string below
json = "{}"
# create an instance of DeleteExperimentRunsRequest from a JSON string
delete_experiment_runs_request_instance = DeleteExperimentRunsRequest.from_json(json)
# print the JSON string representation of the object
print(DeleteExperimentRunsRequest.to_json())

# convert the object into a dict
delete_experiment_runs_request_dict = delete_experiment_runs_request_instance.to_dict()
# create an instance of DeleteExperimentRunsRequest from a dict
delete_experiment_runs_request_from_dict = DeleteExperimentRunsRequest.from_dict(delete_experiment_runs_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


