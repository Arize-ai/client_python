# TaskRunStatus

Status of a task run. - PENDING - The run has been created but not yet started. - RUNNING - The run is currently in progress. - COMPLETED - The run finished successfully. - FAILED - The run encountered an error and stopped. - CANCELLED - The run was cancelled before completion. - PARTIAL_COMPLETED - The run stopped partway on an error after writing some evaluations.  Responses currently report PARTIAL_COMPLETED runs as CANCELLED. Clients should still handle PARTIAL_COMPLETED, because responses will return it in a future release. 

## Enum

* `PENDING` (value: `'PENDING'`)

* `RUNNING` (value: `'RUNNING'`)

* `COMPLETED` (value: `'COMPLETED'`)

* `FAILED` (value: `'FAILED'`)

* `CANCELLED` (value: `'CANCELLED'`)

* `PARTIAL_COMPLETED` (value: `'PARTIAL_COMPLETED'`)

[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


