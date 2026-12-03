# UpdateEvaluationTaskRequest

PATCH body for `TEMPLATE_EVALUATION`, `CODE_EVALUATION` and `DECISION_JUDGE_EVALUATION` tasks. The types share the same updatable shape; the server derives the task type from the URL's task record. At least one field must be provided.  Evaluators carry one of two mutually exclusive shapes depending on their data granularity. Span evaluators use task-level `query_filter` plus per-evaluator `column_mappings`/`query_filter`. Trace/session evaluators use task-level `query_filters` plus per-evaluator `query_mappings`. Mixing the two shapes returns 400.  `DECISION_JUDGE_EVALUATION` tasks accept only the span shape and only Decision Judge evaluators. Sending `query_filters` or `query_mappings` returns 422. 

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**name** | **str** | New task name. | [optional] 
**sampling_rate** | **float** | Sampling rate between 0 and 1. Only for project-based tasks. Returns 422 on dataset-based tasks.  | [optional] 
**is_continuous** | **bool** | Whether the task runs continuously. Only for project-based tasks. &#x60;true&#x60; returns 422 on dataset-based tasks.  | [optional] 
**query_filter** | **str** | Task-level query filter (span shape). Pass &#x60;null&#x60; to clear. Mutually exclusive with &#x60;query_filters&#x60;.  | [optional] 
**query_filters** | [**TaskQueryFiltersInput**](TaskQueryFiltersInput.md) | Named query filters plus optional expression (trace/session shape). Pass &#x60;null&#x60; to clear the entire multi-query shape (filters and expression together). Mutually exclusive with &#x60;query_filter&#x60;.  | [optional] 
**evaluators** | [**List[TaskEvaluatorInput]**](TaskEvaluatorInput.md) | Replaces the entire evaluator list. At least one evaluator is required when provided. Omit the field to leave evaluators unchanged.  | [optional] 

## Example

```python
from arize._generated.api_client.models.update_evaluation_task_request import UpdateEvaluationTaskRequest

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateEvaluationTaskRequest from a JSON string
update_evaluation_task_request_instance = UpdateEvaluationTaskRequest.from_json(json)
# print the JSON string representation of the object
print(UpdateEvaluationTaskRequest.to_json())

# convert the object into a dict
update_evaluation_task_request_dict = update_evaluation_task_request_instance.to_dict()
# create an instance of UpdateEvaluationTaskRequest from a dict
update_evaluation_task_request_from_dict = UpdateEvaluationTaskRequest.from_dict(update_evaluation_task_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


