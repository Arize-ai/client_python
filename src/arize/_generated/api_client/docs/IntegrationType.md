# IntegrationType

The integration category determines the shape of `config`. Additional types require an explicit list filter so clients can continue to read the default list.  - `LLM`       — a model-provider integration (e.g. OpenAI). - `AGENT`     — connects your own agent, exposed at an HTTP endpoint. - `EVALUATOR` — connects a remote evaluator endpoint. Only returned when                 `type=EVALUATOR` is passed explicitly. Requires the remote                 evaluators feature to be enabled. 

## Enum

* `LLM` (value: `'LLM'`)

* `AGENT` (value: `'AGENT'`)

* `EVALUATOR` (value: `'EVALUATOR'`)

[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


