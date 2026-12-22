<p align="center">
  <a href="https://arize.com/ax">
    <img src="https://storage.googleapis.com/arize-assets/arize-logo-white.jpg" width="600" />
  </a>
  <br/>
  <a target="_blank" href="https://pypi.org/project/arize/">
    <img src="https://img.shields.io/pypi/v/arize?color=blue">
  </a>
  <a target="_blank" href="https://pypi.org/project/arize/">
      <img src="https://img.shields.io/pypi/pyversions/arize">
  </a>
  <a target="_blank" href="https://arize-ai.slack.com/join/shared_invite/zt-2w57bhem8-hq24MB6u7yE_ZF_ilOYSBw#/shared-invite/email">
    <img src="https://img.shields.io/badge/slack-@arize-blue.svg?logo=slack">
  </a>
</p>

---

# Table of Contents <!-- omit in toc -->

- [SAML identity providers](#saml-identity-providers)
- [Overview](#overview)
- [Key Features](#key-features)
- [Installation](#installation)
  - [Optional Dependencies](#optional-dependencies)
  - [Migrating from Version 7](#migrating-from-version-7)
- [Usage](#usage)
  - [Regions](#regions)
  - [Space Resolution](#space-resolution)
  - [Instrumentation](#instrumentation)
  - [Operations on Spans](#operations-on-spans)
    - [Logging spans](#logging-spans)
    - [Listing spans](#listing-spans)
    - [Deleting spans](#deleting-spans)
    - [Annotating spans](#annotating-spans)
    - [Update spans Evaluations, Annotations, and Metadata](#update-spans-evaluations-annotations-and-metadata)
    - [Exporting spans](#exporting-spans)
  - [Traces](#traces)
    - [List Traces](#list-traces)
  - [Operations on ML Models](#operations-on-ml-models)
    - [Stream log ML Data for a Classification use-case](#stream-log-ml-data-for-a-classification-use-case)
    - [Log a batch of ML Data for a Object Detection use-case](#log-a-batch-of-ml-data-for-a-object-detection-use-case)
    - [Exporting ML Data](#exporting-ml-data)
  - [Generate embeddings for your data](#generate-embeddings-for-your-data)
  - [Operations on Datasets](#operations-on-datasets)
    - [List Datasets](#list-datasets)
    - [Create a Dataset](#create-a-dataset)
    - [Get a Dataset](#get-a-dataset)
    - [Delete a Dataset](#delete-a-dataset)
    - [List Dataset Examples](#list-dataset-examples)
    - [Export Dataset Examples](#export-dataset-examples)
    - [Append Dataset Examples](#append-dataset-examples)
    - [Update Dataset Examples](#update-dataset-examples)
    - [Delete Dataset Examples](#delete-dataset-examples)
  - [Operations on Experiments](#operations-on-experiments)
    - [List Experiments](#list-experiments)
    - [Run an Experiment](#run-an-experiment)
    - [Create an Experiment](#create-an-experiment)
    - [Get an Experiment](#get-an-experiment)
    - [Delete an Experiment](#delete-an-experiment)
    - [List Experiment Runs](#list-experiment-runs)
    - [Export Experiment Runs](#export-experiment-runs)
    - [Append Experiment Runs](#append-experiment-runs)
  - [Operations on Prompts](#operations-on-prompts)
    - [List Prompts](#list-prompts)
    - [Create a Prompt](#create-a-prompt)
    - [Get a Prompt](#get-a-prompt)
    - [Update a Prompt](#update-a-prompt)
    - [Delete a Prompt](#delete-a-prompt)
    - [Prompt Versions](#prompt-versions)
    - [Prompt Labels](#prompt-labels)
  - [Operations on Evaluators](#operations-on-evaluators)
    - [List Evaluators](#list-evaluators)
    - [List Evaluator Templates](#list-evaluator-templates)
    - [Create a Template Evaluator](#create-a-template-evaluator)
    - [Create a Code Evaluator](#create-a-code-evaluator)
    - [Create a Remote Evaluator](#create-a-remote-evaluator)
    - [Create a Decision Judge Evaluator](#create-a-decision-judge-evaluator)
    - [Get an Evaluator](#get-an-evaluator)
    - [Update an Evaluator](#update-an-evaluator)
    - [Delete an Evaluator](#delete-an-evaluator)
    - [Evaluator Versions](#evaluator-versions)
    - [Create a Decision Judge Version](#create-a-decision-judge-version)
    - [Delete Evaluator Versions](#delete-evaluator-versions)
  - [Operations on Tasks](#operations-on-tasks)
    - [List Tasks](#list-tasks)
    - [Create a Task](#create-a-task)
      - [Create a Decision Judge Evaluation Task](#create-a-decision-judge-evaluation-task)
    - [Get a Task](#get-a-task)
    - [Trigger a Task Run](#trigger-a-task-run)
    - [Monitor Task Runs](#monitor-task-runs)
  - [Operations on Projects](#operations-on-projects)
    - [List Projects](#list-projects)
    - [Create a Project](#create-a-project)
    - [Get a Project](#get-a-project)
    - [Update a Project](#update-a-project)
    - [Delete a Project](#delete-a-project)
  - [Operations on Organizations](#operations-on-organizations)
    - [List Organizations](#list-organizations)
    - [Get an Organization](#get-an-organization)
    - [Create an Organization](#create-an-organization)
    - [Update an Organization](#update-an-organization)
    - [Delete an Organization](#delete-an-organization)
    - [Add a User to an Organization](#add-a-user-to-an-organization)
    - [Remove a User from an Organization](#remove-a-user-from-an-organization)
  - [Operations on Spaces](#operations-on-spaces)
    - [List Spaces](#list-spaces)
    - [Get a Space](#get-a-space)
    - [Create a Space](#create-a-space)
    - [Update a Space](#update-a-space)
    - [Delete a Space](#delete-a-space)
    - [Add a User to a Space](#add-a-user-to-a-space)
    - [List Space Users](#list-space-users)
    - [Remove a User from a Space](#remove-a-user-from-a-space)
  - [Operations on Users](#operations-on-users)
    - [List Users](#list-users)
    - [Get a User](#get-a-user)
    - [Create a User](#create-a-user)
    - [Update a User](#update-a-user)
    - [Delete a User](#delete-a-user)
    - [Bulk Delete Users](#bulk-delete-users)
    - [Resend a User Invitation](#resend-a-user-invitation)
    - [Reset a User's Password](#reset-a-users-password)
  - [Operations on API Keys](#operations-on-api-keys)
    - [List API Keys](#list-api-keys)
    - [Create an API Key](#create-an-api-key)
    - [Create a Service Key](#create-a-service-key)
    - [Revoke an API Key](#revoke-an-api-key)
    - [Refresh an API Key](#refresh-an-api-key)
  - [Operations on Dashboards](#operations-on-dashboards)
    - [List Dashboards](#list-dashboards)
    - [Create a Dashboard](#create-a-dashboard)
    - [Get a Dashboard](#get-a-dashboard)
    - [Update a Dashboard](#update-a-dashboard)
    - [Delete a Dashboard](#delete-a-dashboard)
    - [List Dashboard Widgets](#list-dashboard-widgets)
    - [Create a Dashboard Widget](#create-a-dashboard-widget)
    - [Get a Dashboard Widget](#get-a-dashboard-widget)
    - [Update a Dashboard Widget](#update-a-dashboard-widget)
    - [Delete a Dashboard Widget](#delete-a-dashboard-widget)
  - [Operations on Alignment](#operations-on-alignment)
    - [List Alignment Tasks](#list-alignment-tasks)
    - [Create an Alignment Task](#create-an-alignment-task)
    - [Get an Alignment Task](#get-an-alignment-task)
    - [Create an Alignment Run](#create-an-alignment-run)
    - [List Alignment Runs](#list-alignment-runs)
  - [Operations on Annotation Configs](#operations-on-annotation-configs)
    - [List Annotation Configs](#list-annotation-configs)
    - [Create an Annotation Config](#create-an-annotation-config)
    - [Get an Annotation Config](#get-an-annotation-config)
    - [Update an Annotation Config](#update-an-annotation-config)
    - [Delete an Annotation Config](#delete-an-annotation-config)
  - [Operations on Resource Restrictions](#operations-on-resource-restrictions)
    - [List Resource Restrictions](#list-resource-restrictions)
    - [Restrict a Resource](#restrict-a-resource)
    - [Unrestrict a Resource](#unrestrict-a-resource)
  - [Operations on Integrations](#operations-on-integrations)
    - [List Integrations](#list-integrations)
    - [Get an Integration](#get-an-integration)
    - [Test a Saved LLM Integration](#test-a-saved-llm-integration)
    - [Create an LLM Integration](#create-an-llm-integration)
      - [Configure an Azure OpenAI Integration](#configure-an-azure-openai-integration)
    - [Create a Decision Judge Integration](#create-a-decision-judge-integration)
    - [Create an Agent Integration](#create-an-agent-integration)
    - [Create an Evaluator Integration](#create-an-evaluator-integration)
    - [Update an Evaluator Integration](#update-an-evaluator-integration)
    - [Update an Integration](#update-an-integration)
    - [Delete an Integration](#delete-an-integration)
- [SDK Configuration](#sdk-configuration)
  - [Logging](#logging)
    - [In Code](#in-code)
    - [Via Environment Variables](#via-environment-variables)
  - [Caching](#caching)
    - [In Code](#in-code-1)
    - [Via Environment Variables](#via-environment-variables-1)
    - [Clean the cache](#clean-the-cache)
  - [Custom Endpoints, Proxies, and On-Prem](#custom-endpoints-proxies-and-on-prem)
    - [Single host and port](#single-host-and-port)
    - [Per-endpoint ports](#per-endpoint-ports)
    - [SSL certificate verification](#ssl-certificate-verification)
    - [Client certificates (mutual TLS)](#client-certificates-mutual-tls)
    - [Egress / CONNECT proxy](#egress--connect-proxy)
    - [Via Environment Variables](#via-environment-variables-2)
- [Community](#community)

# Overview

A helper package to interact with Arize AI APIs.

Arize is an AI engineering platform. It helps engineers develop, evaluate, and observe AI applications and agents.

Arize has both Enterprise and OSS products to support this goal:

- [Arize AX](https://arize.com/) — an enterprise AI engineering platform from development to production, with an embedded AI Copilot
- [Phoenix](https://github.com/Arize-ai/phoenix) — a lightweight, open-source project for tracing, prompt engineering, and evaluation
- [OpenInference](https://github.com/Arize-ai/openinference) — an open-source instrumentation package to trace LLM applications across models and frameworks

We log over 1 trillion inferences and spans, 10 million evaluation runs, and 2 million OSS downloads every month.

# Key Features

- [**_Tracing_**](https://arize.com/docs/ax/instrument/what-are-traces) - Trace your LLM application's runtime using OpenTelemetry-based instrumentation.
- [**_Evaluation_**](https://arize.com/docs/ax/get-started/get-started-evaluations) - Leverage LLMs to benchmark your application's performance using response and retrieval evals.
- [**_Datasets_**](https://arize.com/docs/ax/improve/build-a-dataset) - Create versioned datasets of examples for experimentation, evaluation, and fine-tuning.
- [**_Experiments_**](https://arize.com/docs/ax/improve/set-up-an-experiment) - Track and evaluate changes to prompts, LLMs, and retrieval.
- [**_Playground_**](https://arize.com/docs/ax/concepts/prompts/prompt-playground)- Optimize prompts, compare models, adjust parameters, and replay traced LLM calls.
- [**_Prompt Management_**](https://arize.com/docs/ax/concepts/prompts/prompt-hub)- Manage and test prompt changes systematically using version control, tagging, and experimentation.

# Installation

Install the base package:

```bash
pip install arize
```

## Optional Dependencies

The following optional extras provide specialized functionality:

> **Note:** The `otel` extra installs the `arize-otel` package, which is also available as a standalone package. If you only need auto-instrumentation without the full SDK, install `arize-otel` directly.

| Extra | Install Command | What It Provides |
|-------|----------------|------------------|
| **otel** | `pip install arize[otel]` | OpenTelemetry auto-instrumentation package (arize-otel) for automatic tracing |
| **embeddings** | `pip install arize[embeddings]` | Automatic embedding generation for NLP, CV, and structured data (Pillow, datasets, tokenizers, torch, transformers) |
| **mimic** | `pip install arize[mimic]` | MIMIC explainer for model interpretability |

Install multiple extras:

```bash
pip install arize[otel,embeddings,mimic]
```

## Migrating from Version 7

If you're upgrading from version 7, please refer to the [Migration Guide](https://arize.com/docs/api-clients/python/version-8/migration/index) for detailed migration steps and breaking changes.

# Usage

## Regions

Choose the region where your account is hosted. The public regions are `US`, `EU`, and `CA`. The default uses the normal US GCP deployment.

```python
from arize import ArizeClient, Region

client = ArizeClient(api_key="your-api-key", region=Region.US)
```

You can also pass `region="US"` or set `ARIZE_REGION=US`. Friendly names are case-insensitive. The GCP identifiers and enum names remain valid aliases:

| Public region | Identifier | Enum alias |
| --- | --- | --- |
| `US` | `us-central-1a` | `Region.US_CENTRAL_1A` |
| `EU` | `eu-west-1a` | `Region.EU_WEST_1A` |
| `CA` | `ca-central-1a` | `Region.CA_CENTRAL_1A` |

The unfinished AWS US East deployment is not a supported public region. `us-east-1b` and `us-east-1` are rejected. Use custom endpoints for self-hosted deployments.

## Space Resolution

Throughout the SDK, any parameter named `space` accepts either a **space ID** (e.g. `"spc_abc123"`) or a **space name** (e.g. `"my-space"`). The SDK resolves the identifier automatically:

- If the value looks like a base64-encoded resource ID, it is used as a space ID directly.
- Otherwise, it is treated as a case-insensitive substring filter on space names.

```python
# Both of these are equivalent if your space is named "my-space"
client.datasets.list(space="U3BhY2U6OTA1MDoxSmtS")
client.datasets.list(space="my-space")
```

## Instrumentation

See [arize-otel in PyPI](https://pypi.org/project/arize-otel/):

```python
from arize.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor

# Setup OpenTelemetry via our convenience function
tracer_provider = register(
    space_id=SPACE_ID,
    api_key=API_KEY,
    project_name="agents-cookbook",
)

# Start instrumentation
OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
```

## Operations on Spans

Use `arize.spans` to interact with spans: log spans into Arize, update the span's
evaluations, annotations and metadata in bulk.

### Logging spans

```python
from arize import ArizeClient

client = ArizeClient(api_key=API_KEY)
SPACE_ID = "<your-space-id>"
PROJECT_NAME = "<your-project-name>"

client.spans.log(
    space_id=SPACE_ID,
    project_name=PROJECT_NAME,
    dataframe=spans_df,
    # evals_df=evals_df, # Optionally pass the evaluations together with the spans
)
```

### Listing spans

Use `list` to retrieve a page of spans. Set `included_columns` to return only
the columns you need, or set `excluded_columns` to omit large columns. Do not
set both. Fixed span fields are always returned. Set
`truncate_string_length` to shorten long string values inside each span's
`attributes` object. Strings longer than the limit are cut and end with `…`,
which counts toward the limit. Span IDs, names, status, timestamps,
annotations, evaluations, and events are not truncated.

```python
from arize import ArizeClient

client = ArizeClient(api_key=API_KEY)
spans = client.spans.list(
    project="<your-project-id>",
    excluded_columns=["attributes.embedding.vectors"],
    truncate_string_length=200,
)
for span in spans.spans:
    print(span.name)
```

### Deleting spans

Use `delete_by_ids` to permanently delete up to 5000 spans from the last two
years by ID.

Spans from the last 30 days are deleted during the call. Older spans are
queued, and a daily background run deletes them; retrying queued IDs does not
speed this up. When `completed` is `True`, each requested ID appears in
exactly one of `deleted_span_ids`, `queued_for_deletion_span_ids`, or
`not_deleted_span_ids`. If `completed` is `False`, retry, or send fewer IDs
per request.

```python
from datetime import datetime, timezone
from arize import ArizeClient

client = ArizeClient(api_key=API_KEY)
resp = client.spans.delete_by_ids(
    project="<your-project-id>",
    span_ids=["<span-id-1>", "<span-id-2>"],
)
print(resp.deleted_span_ids, resp.queued_for_deletion_span_ids)
```

To delete every span in whole UTC days, use `delete_by_time_range` with
`start_time` and `end_time` set to exactly 00:00 UTC. `start_time` is inclusive and `end_time`
is exclusive, so the example below deletes January 1 through January 7. Days
are counted by when Arize received each span, not when it started, and spans
received after the delete are kept. The range cannot include the last 7 days,
and you need permission to delete the project. The response lists the deleted
range in `deleted_intervals`. This cannot be undone.

```python
resp = client.spans.delete_by_time_range(
    project="<your-project-id>",
    start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
    end_time=datetime(2026, 1, 8, tzinfo=timezone.utc),
)
print(resp.deleted_intervals)
```

### Annotating spans

Use `annotate` to write human annotations to a batch of records via the REST API.
`granularity` selects what each `record_id` identifies: a span (`SPAN`, the
default), a trace's root span (`TRACE`), or a session (`SESSION`, written to
the root span of the session's earliest trace). Up to 1000 records may be
annotated per request for `SPAN`/`TRACE`; up to 100 for `SESSION`.

`start_time`/`end_time` bound the lookup window and are both optional: when
omitted, `end_time` defaults to now and `start_time` defaults to 31 days
before that (7 days for `SESSION`). If the record is older than the default
window, pass `start_time` explicitly or the record won't be found.

```python
from datetime import datetime, timedelta, timezone
from arize import ArizeClient
from arize.spans.types import AnnotateRecordInput, AnnotationInput, RecordGranularity

client = ArizeClient(api_key=API_KEY)

end_time = datetime.now(timezone.utc)
start_time = end_time - timedelta(days=7)

client.spans.annotate(
    project="<your-project-id>",
    annotations=[
        AnnotateRecordInput(
            record_id="<session-id>",
            values=[AnnotationInput(name="quality", label="good")],
        ),
    ],
    granularity=RecordGranularity.SESSION,  # optional; defaults to SPAN
    start_time=start_time,
    end_time=end_time,
)
```

### Update spans Evaluations, Annotations, and Metadata

```python
from arize import ArizeClient

client = ArizeClient(api_key=API_KEY)
SPACE_ID = "<your-space-id>"
PROJECT_NAME = "<your-project-name>"

client.spans.update_evaluations(
    space_id=SPACE_ID,
    project_name=PROJECT_NAME,
    dataframe=evals_df,
    # force_http=... # Optionally pass force_http to update evaluations via HTTP instead of gRPC, defaults to False
)

client.spans.update_annotations(
    space_id=SPACE_ID,
    project_name=PROJECT_NAME,
    dataframe=annotations_df,
)

client.spans.update_metadata(
    space_id=SPACE_ID,
    project_name=PROJECT_NAME,
    dataframe=metadata_df,
)
```

### Exporting spans

Use the `export_to_df` or `export_to_parquet` to export large amounts of spans from Arize.

```python
from arize import ArizeClient
from datetime import datetime

FMT  = "%Y-%m-%d"
start_time = datetime.strptime("2024-01-01",FMT)
end_time = datetime.strptime("2026-01-01",FMT)

client = ArizeClient(api_key=API_KEY)
SPACE_ID = "<your-space-id>"
PROJECT_NAME = "<your-project-name>"

df = client.spans.export_to_df(
    space_id=SPACE_ID,
    project_name=PROJECT_NAME,
    start_time=start_time,
    end_time=end_time,
)
```

To export a random sample of traces instead of everything, pass `sample_rate`
(a fraction in `[1e-6, 1]`). Sampling happens server-side by trace id, so whole
traces are kept together and re-running the export returns the same sample:

```python
df = client.spans.export_to_df(
    space_id=SPACE_ID,
    project_name=PROJECT_NAME,
    start_time=start_time,
    end_time=end_time,
    sample_rate=0.1,  # export ~10% of traces
)
```

## Traces

Use `client.traces` to list traces for a project. Each returned trace carries
its full (flat) list of spans plus lightweight roll-up metadata, including
`root_span_id` and a `spans_truncated` flag. Traces are returned newest-first.

### List Traces

You can list traces for a project using `client.traces.list()`. Pass `project`
as a name (with `space`) or as an ID. Optional `start_time`/`end_time`,
`filter`, `limit`, and `cursor` (opaque pagination token) narrow the results.

The `filter` uses the same expression syntax as `client.spans.list()`, but the
semantics differ: a `filter` selects traces that contain at least one matching
span (the matching span is usually a child, not the root), rather than only
traces whose root span matches.

> **Note:** This is a **beta** endpoint and may change without notice.

```python
from arize import ArizeClient

client = ArizeClient(api_key=API_KEY)
SPACE = "<your-space-id-or-name>"
PROJECT = "<your-project-name-or-id>"

resp = client.traces.list(
    project=PROJECT,
    space=SPACE, # Optional when PROJECT is an ID
    # start_time=..., # Optional, inclusive lower bound (defaults to 7 days ago)
    # end_time=...,   # Optional, exclusive upper bound (defaults to now)
    # filter="status_code = 'ERROR'",
    # limit=...,      # Optional, defaults to 50
    # cursor=...,     # Optional, opaque pagination cursor
)

traces = resp.traces
for trace in traces:
    print(trace.trace_id, trace.root_span_id, trace.spans_truncated, len(trace.spans))

# Paginate using the opaque cursor returned by the server
next_cursor = resp.pagination.next_cursor
```

## Operations on ML Models

Use `arize.ml` to interact with ML models: log ML data (training, validation, production)
into Arize, either streaming or in batches.

### Stream log ML Data for a Classification use-case

```python
from arize import ArizeClient
from arize.ml.types import ModelTypes, Environments

client = ArizeClient(api_key=API_KEY)
SPACE_ID = "<your-space-id>"
MODEL_NAME = "<your-model-name>"

features=...
embedding_features=...

response = client.ml.log_stream(
    space_id=SPACE_ID,
    model_name=MODEL_NAME,
    model_type=ModelTypes.SCORE_CATEGORICAL,
    environment=Environments.PRODUCTION,
    prediction_label=("not fraud",0.3),
    actual_label=("fraud",1.0),
    features=features,
    embedding_features=embedding_features,
)
```

### Log a batch of ML Data for a Object Detection use-case

```python
from arize import ArizeClient
from arize.ml.types import ModelTypes, Environments

client = ArizeClient(api_key=API_KEY)
SPACE_ID = "<your-space-id>"
MODEL_NAME = "<your-model-name>"
MODEL_VERSION = "1.0"

from arize.ml.types import Schema, EmbeddingColumnNames, ObjectDetectionColumnNames, ModelTypes, Environments

tags = ["drift_type"]
embedding_feature_column_names = {
    "image_embedding": EmbeddingColumnNames(
        vector_column_name="image_vector", link_to_data_column_name="url"
    )
}
object_detection_prediction_column_names = ObjectDetectionColumnNames(
    bounding_boxes_coordinates_column_name="prediction_bboxes",
    categories_column_name="prediction_categories",
    scores_column_name="prediction_scores",
)
object_detection_actual_column_names = ObjectDetectionColumnNames(
    bounding_boxes_coordinates_column_name="actual_bboxes",
    categories_column_name="actual_categories",
)

# Define a Schema() object for Arize to pick up data from the correct columns for logging
schema = Schema(
    prediction_id_column_name="prediction_id",
    timestamp_column_name="prediction_ts",
    tag_column_names=tags,
    embedding_feature_column_names=embedding_feature_column_names,
    object_detection_prediction_column_names=object_detection_prediction_column_names,
    object_detection_actual_column_names=object_detection_actual_column_names,
)

# Logging Production DataFrame
response = client.ml.log_batch(
    space_id=SPACE_ID,
    model_name=MODEL_NAME,
    model_type=ModelTypes.OBJECT_DETECTION,
    dataframe=prod_df,
    schema=schema,
    environment=Environments.PRODUCTION,
    model_version = MODEL_VERSION, # Optionally pass a model version
)
```

### Exporting ML Data

Use the `export_to_df` or `export_to_parquet` to export large amounts of spans from Arize.

```python
from arize import ArizeClient
from datetime import datetime

FMT  = "%Y-%m-%d"
start_time = datetime.strptime("2024-01-01",FMT)
end_time = datetime.strptime("2026-01-01",FMT)

client = ArizeClient(api_key=API_KEY)
SPACE_ID = "<your-space-id>"
MODEL_NAME = "<your-model-name>"
MODEL_VERSION = "1.0"

df = client.ml.export_to_df(
    space_id=SPACE_ID,
    model_name=MODEL_NAME,
    environment=Environments.TRAINING,
    model_version=MODEL_VERSION,
    start_time=start_time,
    end_time=end_time,
)
```

## Generate embeddings for your data

```python
import pandas as pd
from arize.embeddings import EmbeddingGenerator, UseCases

# You can check available models
print(EmbeddingGenerator.list_pretrained_models())

# Example dataframe
df = pd.DataFrame(
    {
        "text": [
            "Hello world.",
            "Artificial Intelligence is the future.",
            "Spain won the FIFA World Cup on 2010.",
        ],
    }
)
# Instantiate the generator for your usecase, selecting the base model
generator = EmbeddingGenerator.from_use_case(
    use_case=UseCases.NLP.SEQUENCE_CLASSIFICATION,
    model_name="distilbert-base-uncased",
    tokenizer_max_length=512,
    batch_size=100,
)

# Generate embeddings
df["text_vector"] = generator.generate_embeddings(text_col=df["text"])
```

## Operations on Datasets

### List Datasets

You can list all datasets that the user has access to using `client.datasets.list()`. You can use the `limit` parameter to specify the maximum number of datasets desired in the response and you can specify `space` to filter by space. The `space` parameter accepts either a space ID (e.g. `"U3BhY2U6OTA1MDoxSmtS"`) or a space name for substring filtering. You can also filter by dataset `name`.

```python
resp = client.datasets.list(
    name=... # Optional, case-insensitive substring filter on dataset name
    space=... # Optional, space ID (e.g. "U3BhY2U6OTA1MDoxSmtS") or space name (e.g. "my-space")
    limit=... # Optional, defaults to 100
)
```

The response is an object of type `DatasetsList200Response`, and you can access the list of datasets via its `datasets` attribute. In addition, you can transform the response object to a dictionary, to JSON format, or a pandas dataframe.

```python
# Get the list of datasets from the response
dataset_list = resp.datasets
# Get the response as a dictionary
resp_dict = resp.to_dict()
# Get the response in JSON format
resp_json = resp.to_json()
# Get the response as a pandas dataframe
resp_df = resp.to_df()
```

### Create a Dataset

You can create a dataset using `client.datasets.create()`. You must pass examples — we currently don't support creating an empty dataset. Examples can be provided as a list of dictionaries, a pandas dataframe, or a path to a Parquet or Arrow IPC file (or a directory of them). File paths are streamed via Arrow Flight one record batch at a time, so the dataset is never loaded into memory.

```python
examples = [
    {
        "eval.Correctness Basic.explanation": "The query indicates that the user is having trouble accessing their account on their laptop, while access on their phone is still working. This suggests a potential issue with the login process on the laptop, which aligns with the 'Login Issues' queue. The mention of a possible change in the account could relate to login credentials or settings affecting the laptop specifically, but it still falls under the broader category of login issues.",
        "eval.Correctness Basic.label": "correct",
        "eval.Correctness Basic.score": 1,
        "llm output": "Login Issues",
        "query": "I can't get in on my laptop anymore, but my phone still works fine — could this be because I changed something in my account?"
    },
    {
        "eval.Correctness Basic.explanation": "The query is about a user who signed up but is unable to log in because the system says no account is found. This issue is related to the login process, as the user is trying to access their account and is facing a problem with the login system recognizing their account. Therefore, assigning this query to the 'Login Issues' queue is appropriate.",
        "eval.Correctness Basic.label": "correct",
        "eval.Correctness Basic.score": 1,
        "llm output": "Login Issues",
        "query": "Signed up ages ago but never got around to logging in — now it says no account found. Do I start over?"
    }
]
```

If the number of examples is too large, the client SDK will try to send the data via Arrow Flight via gRPC for better performance. If you want to force the data transfer to HTTP you can use the `force_http` flag. File paths always use Flight, so `force_http` is not allowed with them. Passing `version_name` to name the initial dataset version also forces the Arrow Flight upload path (so `force_http=True` is not allowed with `version_name`). After creating a dataset, you can inspect its version IDs via `created_dataset.versions` (or `client.datasets.get(dataset=...).versions`). The response is a `Dataset` object.

```python
created_dataset = client.datasets.create(
    space="<space-id-or-name>",
    name="<your-dataset-name>", # Name must be unique within a space
    examples=..., # List of dictionaries, pandas dataframe, or Parquet/Arrow path(s)
    # version_name=... # Optional name for the initial version (uploads via gRPC + Flight)
    # force_http=... # Optionally pass force_http to create datasets via HTTP instead of gRPC, defaults to False
)
```

The `Dataset` object also has convenience methods:

```python
# Get the response as a dictionary
dataset_dict = created_dataset.to_dict()
# Get the response in JSON format
dataset_json = created_dataset.to_json()
```

### Get a Dataset

To get a dataset by its ID or name use `client.datasets.get()`. You can optionally pass `space` for disambiguation when looking up by name. The returned type is `Dataset`.

```python
dataset = client.datasets.get(
    dataset=... # The dataset ID or name
    space=... # Optional, space ID or name (required when looking up by dataset name)
)
```

### Delete a Dataset

To delete a dataset by its ID or name use `client.datasets.delete()`. The call returns `None` if successful deletion took place, error otherwise.

```python
client.datasets.delete(
    dataset=... # The dataset ID or name
    space=... # Optional, space ID or name (required when looking up by dataset name)
)
```

### List Dataset Examples

You can list the examples of a given dataset using `client.datasets.list_examples()`. You can specify the number of examples desired using the `limit` parameter. If you want all examples, use `all=True`, which exports data using Arrow Flight via gRPC for increased performance.

```python
resp = client.datasets.list_examples(
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name
    dataset_version_id=..., # Optional, defaults to latest version
    limit=... # number of desired examples. Defaults to 100
    all=... # Whether or not to export all of the examples. Defaults to False
)
```

For more complex queries, pass an optional SQL-like `filter` to narrow results by example columns and `annotation.<name>.*` fields. `filter` is not supported when `all=True`.

```python
resp = client.datasets.list_examples(
    dataset="<your-dataset-id-or-name>",
    filter="\"llm output\" = 'Login Issues'",
    limit=50,
)
```

The response is an object of type `DatasetsExamplesList200Response`, and you can access the list of examples via its `examples` attribute. In addition, you can transform the response object to a dictionary, to JSON format, or a pandas dataframe.

```python
# Get the list of examples from the response
examples_list = resp.examples
# Get the response as a dictionary
resp_dict = resp.to_dict()
# Get the response in JSON format
resp_json = resp.to_json()
# Get the response as a pandas dataframe
resp_df = resp.to_df()
```

### Export Dataset Examples

To export all examples of a dataset to a Parquet file, use `client.datasets.export_to_parquet()`. Examples are streamed from Arize via Arrow Flight and written batch by batch, so datasets larger than available memory can be exported. The file holds the same rows and columns as `list_examples(all=True)`, except that JSON-valued columns are stored as JSON strings. The file is written to `<path>.partial` and renamed when the export completes, so a failed export leaves any existing file at `path` unchanged.

```python
client.datasets.export_to_parquet(
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name (required when dataset is a name)
    dataset_version_id=..., # Optional, defaults to the latest version
    path="examples.parquet",
)
```

### Append Dataset Examples

You can append examples to an existing dataset version using `client.datasets.append_examples()`. This creates a new dataset version with the appended data and returns the updated `Dataset` object.

```python
updated_dataset = client.datasets.append_examples(
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name
    dataset_version_id="<version-id-to-append-to>",
    examples=..., # List of dictionaries or pandas dataframe
)
```

### Update Dataset Examples

You can update the content of existing dataset examples using `client.datasets.update_examples()`. Examples are matched by their existing `id`; an `id` not found in the targeted version is ignored (no error, no insert — use `append_examples` to add new examples). Pass `new_version` to snapshot the update as a new dataset version instead of updating in place.

```python
updated_version = client.datasets.update_examples(
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name
    dataset_version_id="<version-id-to-update>", # Optional, defaults to latest version
    examples=[
        {"id": "<existing-example-id>", "question": "...", "answer": "..."},
    ],
    new_version=..., # Optional, name for a new version; omit to update in place
)
```

### Delete Dataset Examples

You can delete a batch of examples from a dataset version using `client.datasets.delete_examples()`. Examples are removed in place from the given `dataset_version_id` (no new version is created). The delete is partial-tolerant and idempotent, so re-submitting already-deleted IDs is safe. Up to 1000 example IDs may be deleted per request, and they must not contain duplicate or empty values.

```python
resp = client.datasets.delete_examples(
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name
    dataset_version_id="<version-id-to-delete-from>",
    examples=..., # List of example IDs to delete (1-1000, no duplicates or empty values)
)
```

The response is an object of type `DeleteDatasetExamplesResponse`. Use `completed` to check whether the operation finished (retry the full request if `False`), `deleted_example_ids` for the IDs confirmed deleted, and `not_deleted_example_ids` for requested IDs that were not deleted (not found in the selected version, or not completed).

```python
# Whether the operation finished and no retry is needed
completed = resp.completed
# IDs confirmed deleted in this request
deleted = resp.deleted_example_ids
# Requested IDs that were not deleted
not_deleted = resp.not_deleted_example_ids
```

## Operations on Experiments

### List Experiments

You can list all experiments that the user has access to using `client.experiments.list()`. You can use the `limit` parameter to specify the maximum number of experiments desired in the response, and narrow the results by scope: pass `dataset` for only the experiments run on that dataset, or `space` for every experiment in that space — including those with no dataset. The two are mutually exclusive.

```python
resp = client.experiments.list(
    dataset=... # Optional, dataset ID or name
    space=... # Optional, space ID or name
    limit=... # Optional, defaults to 100
)
```

The response is an object of type `ExperimentsList200Response`, and you can access the list of experiments via its `experiments` attribute. In addition, you can transform the response object to a dictionary, to JSON format, or a pandas dataframe.

```python
# Get the list of experiments from the response
experiment_list = resp.experiments
# Get the response as a dictionary
resp_dict = resp.to_dict()
# Get the response in JSON format
resp_json = resp.to_json()
# Get the response as a pandas dataframe
resp_df = resp.to_df()
```

### Run an Experiment

You can run an experiment on a dataset using `client.experiments.run()` by defining a task, evaluators (optional), and passing the dataset id or name of the dataset you want to use, together with a name for the experiment. The function will download the entire dataset from Arize (unless cached, see caching section under "SDK Configuration"), execute the task to obtain an output, and perform evaluations (if evaluators were passed). The experiments will also be traced, and these traces will be visible in Arize. The experiment will be created and the data logged into Arize automatically. You can avoid logging to Arize by making `dry_run=True`. The function will return the `Experiment` object (or `None` if `dry_run=True`) together with the dataframe with the experiment data.

```python
from arize.experiments import ExperimentMetadata

experiment, experiment_df = client.experiments.run(
    name="<name-your-experiment>",
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name
    task=..., # The task to be performed in the experiment.
    evaluators=..., # Optional: The evaluators to use in the experiment.
    dry_run=..., # If True, the experiment result will not be uploaded to Arize. Defaults to False
    dry_run_count=..., # Number of examples of the dataset to use in the dry run. Defaults to 10
    concurrency=..., # The number of concurrent tasks to run. Defaults to 3.
    set_global_tracer_provider=..., # If True, sets the global tracer provider for the experiment. Defaults to False
    exit_on_error=..., # If True, the experiment will stop running on first occurrence of an error. Defaults to False
    metadata=ExperimentMetadata(user_id="...", user_email="..."), # Optional: metadata attached to every experiment span
)
```

`metadata` accepts an [`ExperimentMetadata`](https://arize.com/docs/api-clients/python/version-8/client-resources/experiments) typed dict (for IDE autocomplete on known fields like `user_id`, `user_name`, `user_email`) or any plain `dict[str, str]` for custom fields. Dataset fields (`dataset_id`, `dataset_name`, `dataset_version_id`) are always populated automatically. Both can be combined via dict unpacking:

```python
metadata={
    **ExperimentMetadata(user_email="alice@example.com"),
    "team": "ml-platform",
    "git_sha": "abc123",
}
```

The `Experiment` object also has convenience methods:

```python
# Get the response as a dictionary
experiment_dict = experiment.to_dict()
# Get the response in JSON format
experiment_json = experiment.to_json()
```

### Create an Experiment

It is possible that you have run the experiment yourself without the above function, and hence you already have experiment data that you want to send to Arize. In this case, use the `client.experiments.create()` method by passing the runs data as a list of dictionaries, a pandas dataframe, or a path to a Parquet or Arrow IPC file (or a directory of them). File paths are streamed via Arrow Flight one record batch at a time and require `dataset`. Passing `dataset_version_id` pins the experiment to a specific dataset version (obtained from `client.datasets.get(dataset=...).versions`) and also uploads via Arrow Flight (so `force_http=True` is not allowed with `dataset_version_id`).

> NOTE: If you don't have experiment data and want to run an experiment, see the `client.experiments.run()` section above.

An experiment belongs to a space and may optionally be associated with a dataset. Pass exactly one of:

- `dataset` — associates the experiment with a dataset, so its runs can reference that dataset's examples.
- `space` — creates the experiment directly in a space, with no dataset.

In addition, you must specify which column holds the `output` using `ExperimentTaskFieldNames`. Also set `example_id` there when you pass `dataset`, so each run can be matched to the example it ran against; it isn't used for an experiment with no dataset. If you have evaluation data, indicate the evaluation columns using `EvaluationResultFieldNames`.

If the number of runs is too large, the client SDK will try to send the data via Arrow Flight via gRPC for better performance. If you want to force the data transfer to HTTP you can use the `force_http` flag. Experiments with no dataset always upload via HTTP, since the gRPC + Flight path only supports dataset-associated experiments. The response is an `Experiment` object.

```python
from arize.experiments.types import ExperimentTaskFieldNames, EvaluationResultFieldNames

# Associated with a dataset: runs reference the dataset's examples.
created_experiment = client.experiments.create(
    name="<your-experiment-name>", # Name must be unique within the dataset
    dataset="<your-dataset-id-or-name>",
    space=..., # Optional, space ID or name, used to resolve `dataset` by name
    # dataset_version_id=... # Optional, pin the experiment to a specific dataset version (uploads via gRPC + Flight)
    experiment_runs=..., # List of dictionaries, pandas dataframe, or Parquet/Arrow path(s)
    task_fields=ExperimentTaskFieldNames(
        output="<your-output-column>",
        example_id="<your-example-id-column>",
    ),
    evaluator_columns=... # Optional
    # force_http=... # Optionally pass force_http to create experiments via HTTP instead of gRPC, defaults to False
)

# No dataset: created directly in a space, and runs need no example ID.
standalone_experiment = client.experiments.create(
    name="<your-experiment-name>", # Name must be unique within the space
    space="<your-space-id-or-name>",
    experiment_runs=...,
    task_fields=ExperimentTaskFieldNames(output="<your-output-column>"),
)
```

### Get an Experiment

To get an experiment by its ID or name use `client.experiments.get()`. The returned type is `Experiment` (does not include experiment runs — use `list_runs()` for those).

```python
experiment = client.experiments.get(
    experiment=... # The experiment ID or name
    dataset=... # Optional, dataset ID or name, to look up by name within a dataset
    space=... # Optional, space ID or name; looks up by name within the space when
              # `dataset` is omitted, which is the only option for an experiment
              # with no dataset
)
```

### Delete an Experiment

To delete an experiment by its ID or name use `client.experiments.delete()`. The call returns `None` if successful deletion took place, error otherwise.

```python
client.experiments.delete(
    experiment=... # The experiment ID or name
    dataset=... # Optional, dataset ID or name
    space=... # Optional, space ID or name
)
```

### List Experiment Runs

You can list the runs of a given experiment using `client.experiments.list_runs()` and passing the experiment ID or name. You can specify the number of runs desired using the `limit` parameter. For more complex queries, pass an SQL-like `filter` expression: it supports unprefixed `id`, `output`, `example_id`, custom run columns, `eval.<name>.score`, `eval.<name>.label`, `eval.<name>.explanation`, `eval.<name>.metadata.*`, and `annotation.<name>.*` when present. Runs are returned in stable `id` ascending order; pass the cursor from a previous response's `pagination.next_cursor` to fetch the next page, keeping the filter unchanged across pages. If you want all runs, consider using the `all=True` parameter, which will make it so the SDK exports the data using Arrow Flight via gRPC, for increased performance (`filter` is not supported with `all=True`).

```python
resp = client.experiments.list_runs(
    experiment="<your-experiment-id-or-name>",
    dataset=..., # Optional, dataset ID or name
    space=..., # Optional, space ID or name
    filter="output = '4'",  # Optional SQL-like filter expression
    limit=..., # number of desired runs. Defaults to 50; valid range 1-500
    all=... # Whether or not to export all of the runs. Defaults to False
)
```

The response is an object of type `ExperimentsRunsList200Response`, and you can access the list of runs via its `experiment_runs` attribute. In addition, you can transform the response object to a dictionary, to JSON format, or a pandas dataframe.

```python
# Get the list of runs from the response
run_list = resp.experiment_runs
# Get the response as a dictionary
resp_dict = resp.to_dict()
# Get the response in JSON format
resp_json = resp.to_json()
# Get the response as a pandas dataframe
resp_df = resp.to_df()
```

### Export Experiment Runs

To export all runs of an experiment to a Parquet file, use `client.experiments.export_to_parquet()`. Runs are streamed from Arize via Arrow Flight and written batch by batch, so experiments larger than available memory can be exported. The file holds the same rows and columns as `list_runs(all=True)`, except that JSON-valued columns are stored as JSON strings. The file is written to `<path>.partial` and renamed when the export completes, so a failed export leaves any existing file at `path` unchanged.

```python
client.experiments.export_to_parquet(
    experiment="<your-experiment-id-or-name>",
    dataset=..., # Optional, dataset ID or name
    space=..., # Optional, space ID or name (required when dataset is a name, or when experiment is a name and dataset is omitted)
    path="runs.parquet",
)
```

### Append Experiment Runs

Append between 1 and 1000 new runs to an existing experiment using `client.experiments.append_runs()`. Each run must include `output`; `example_id` (the ID of an example from the experiment's dataset) is required only when the target experiment is associated with a dataset. The response includes the updated experiment and the generated run IDs in input order (`run_ids`).

```python
result = client.experiments.append_runs(
    experiment="<your-experiment-id-or-name>",
    dataset=...,  # Optional, dataset ID or name (required when experiment is a name)
    space=...,    # Optional, space ID or name (required when dataset is a name)
    experiment_runs=[
        {"example_id": "ex-1", "output": "The answer is 42"},
        {"example_id": "ex-2", "output": "Paris"},
    ],
    # experiment_runs also accepts a pandas DataFrame
)
print(result.run_ids)  # IDs of the appended runs, in input order
```

## Operations on Prompts

Use `client.prompts` to manage prompts and their versions in Arize's Prompt Hub.

### List Prompts

```python
resp = client.prompts.list(
    name=..., # Optional, case-insensitive substring filter on prompt name
    space=..., # Optional, space ID or name
    limit=..., # Optional, defaults to 100
)
prompt_list = resp.prompts
```

### Create a Prompt

Creating a prompt also creates its first version. You must specify the space, a name, and the prompt content.

```python
from arize.prompts.types import InputVariableFormat, LlmProvider, LLMMessage, InvocationParams

prompt = client.prompts.create(
    space="<space-id-or-name>",
    name="<your-prompt-name>",
    commit_message="Initial version",
    input_variable_format=InputVariableFormat.F_STRING, # or MUSTACHE
    provider=LlmProvider.OPEN_AI,
    messages=[
        LLMMessage(role="SYSTEM", content="You are a helpful assistant."),
        LLMMessage(role="USER", content="Answer this question: {question}"),
    ],
    description=..., # Optional
    model=..., # Optional model name
    invocation_params=..., # Optional
)
```

### Get a Prompt

To get a prompt by its ID or name use `client.prompts.get()`. You can optionally request a specific version by `version_id` or by `label`. Defaults to the latest version. The returned type is `PromptWithVersion`.

```python
prompt = client.prompts.get(
    prompt="<your-prompt-id-or-name>",
    space=..., # Optional, space ID or name
    version_id=..., # Optional, get a specific version
    label=..., # Optional, get the version with this label (e.g. "production")
)
```

### Update a Prompt

```python
updated_prompt = client.prompts.update(
    prompt="<prompt-id-or-name>",
    space=..., # Optional
    description="Updated description",
)
```

### Delete a Prompt

```python
client.prompts.delete(
    prompt="<prompt-id-or-name>",
    space=..., # Optional
)
```

### Prompt Versions

You can list all versions of a prompt, create new versions, and retrieve a specific version.

```python
# List versions
versions = client.prompts.list_versions(
    prompt="<prompt-id-or-name>",
    space=..., # Optional
    limit=..., # Optional, defaults to 100
)

# Get a specific version
version = client.prompts.get_version(version_id="<version-id>")

# Create a new version
new_version = client.prompts.create_version(
    prompt="<prompt-id-or-name>",
    space=..., # Optional
    commit_message="Update system prompt",
    input_variable_format=InputVariableFormat.F_STRING,
    provider=LlmProvider.OPEN_AI,
    messages=[...],
    model=..., # Optional
    invocation_params=..., # Optional
)
```

### Prompt Labels

Labels allow you to tag a specific prompt version with a named alias (e.g. `"production"`, `"staging"`).

```python
# Get the version currently tagged with a label
version = client.prompts.get_version_by_label(
    prompt="<prompt-id-or-name>",
    space=..., # Optional
    label_name="production",
)

# Set labels on a version (replaces all existing labels)
client.prompts.set_labels(
    version_id="<version-id>",
    labels=["production", "v2"],
)

# Delete a single label from a version
client.prompts.delete_label(
    version_id="<version-id>",
    label_name="staging",
)
```

## Operations on Evaluators

Use `client.evaluators` to manage evaluators and their versions. Four evaluator
types are supported: `template` (LLM-based), `code` (managed built-in or custom Python),
`remote` (customer-hosted HTTP endpoint via an EVALUATOR integration), and
`decision judge` (typed questions answered by a Decision Judge model).

### List Evaluators

```python
resp = client.evaluators.list(
    name=..., # Optional, case-insensitive substring filter on evaluator name
    space=..., # Optional, space ID or name
    evaluator_type=..., # Optional, e.g. EvaluatorType.DECISION_JUDGE
    limit=..., # Optional, defaults to 100
)
evaluator_list = resp.evaluators
```

Decision Judge evaluators are listed only when you pass
`evaluator_type=EvaluatorType.DECISION_JUDGE`; without a filter, every other
type is returned.

### List Evaluator Templates

```python
resp = client.evaluators.list_templates()
for template in resp.evaluator_templates:
    print(template.column_name, template.display_name)
```

Returns the built-in LLM-as-a-judge catalog. It is not paginated. To create an
evaluator from one, map its `column_name` to `template_config.name`, and its
`template`, `classification_choices`, `direction`, and `data_granularity` onto
the same-named `template_config` fields of `create_template_evaluator`. When the
template's `data_granularity` is `None`, pass `"SPAN"` or omit it.

### Create a Template Evaluator

```python
from arize.evaluators.types import TemplateConfigInput

evaluator = client.evaluators.create_template_evaluator(
    name="<your-evaluator-name>",
    space="<space-id-or-name>",
    commit_message="Initial version",
    template_config=TemplateConfigInput(...),
    description=..., # Optional
)
```

### Create a Code Evaluator

```python
from arize.evaluators.types import ManagedCodeConfigInput

evaluator = client.evaluators.create_code_evaluator(
    name="<your-evaluator-name>",
    space="<space-id-or-name>",
    commit_message="Initial version",
    code_config=ManagedCodeConfigInput(
        name="hallucination",
        managed_evaluator="hallucination",
        variables=["input", "output", "context"],
    ),
    description=..., # Optional
)
```

### Create a Remote Evaluator

A remote evaluator calls a customer-hosted HTTPS endpoint. Register the endpoint with an [evaluator integration](#create-an-evaluator-integration) and pass its ID below.
Requires an Enterprise account.

```python
evaluator = client.evaluators.create_remote_evaluator(
    name="<your-evaluator-name>",
    space="<space-id-or-name>",
    integration_id="<evaluator-integration-id>",
    commit_message="Initial version",
    description=..., # Optional
)
```

### Create a Decision Judge Evaluator

A Decision Judge evaluator asks a set of typed questions about each span and
writes one result per question, named `eval.<evaluator name> <question name>.label`
and `.score`. It runs on spans only, and Decision Judge must be enabled for the
account. The AI integration must use a Decision Judge provider (for example an
OpenAI integration with `gpt-6-luna`, or a TypeSafe AI, Perplexity, or
Cloudflare integration; see [Create an LLM Integration](#create-an-llm-integration)).

Each question has a `type` that selects the shape of its `criteria`:

| Type | `criteria` | Notes |
|------|------------|-------|
| `BOOLEAN` | Optional `true_means` and `false_means` | A yes or no answer. Optional `threshold` between 0 and 1, exclusive: the answer is `true` when the model's probability of `true` is at least this value. Defaults to `0.5` |
| `CHOICE` | Required `options`: 2 to 255 labels, each mapped to when it applies | One option from a fixed set |
| `SCORE` | Required `levels`: 2 to 10 descriptions, lowest to highest | Optional `direction`, defaults to `MAXIMIZE` |

```python
from arize.evaluators.types import (
    DecisionJudgeBooleanCriteriaInput,
    DecisionJudgeBooleanQuestionInput,
    DecisionJudgeChoiceCriteriaInput,
    DecisionJudgeChoiceQuestionInput,
    DecisionJudgeScoreCriteriaInput,
    DecisionJudgeScoreQuestionInput,
)

evaluator = client.evaluators.create_decision_judge_evaluator(
    name="support reply",
    space="<space-id-or-name>",
    commit_message="Initial version",
    decision_judge_config={
        "ai_integration_id": "<ai-integration-id>",
        "model_name": "gpt-6-luna",
        "state_template": '{"input": "{input}", "output": "{output}"}',
        "questions": [
            DecisionJudgeBooleanQuestionInput(
                name="resolved",
                type="BOOLEAN",
                instructions="Does the reply resolve the customer's issue?",
                criteria=DecisionJudgeBooleanCriteriaInput(
                    true_means="The reply fully resolves the issue",
                    false_means="The issue is still open after the reply",
                ),
            ),
            DecisionJudgeChoiceQuestionInput(
                name="tone",
                type="CHOICE",
                instructions="What is the tone of the reply?",
                criteria=DecisionJudgeChoiceCriteriaInput(
                    options={
                        "friendly": "Warm and polite",
                        "neutral": "Factual with no particular warmth",
                        "rude": "Dismissive or impolite",
                    }
                ),
            ),
            DecisionJudgeScoreQuestionInput(
                name="helpfulness",
                type="SCORE",
                instructions="How helpful is the reply?",
                criteria=DecisionJudgeScoreCriteriaInput(
                    levels=["Not helpful", "Somewhat helpful", "Very helpful"]
                ),
                direction="MAXIMIZE",
            ),
        ],
    },
    description="Checks support replies", # Optional
)

for question in evaluator.version.decision_judge_config.questions:
    print(question.type, question.name)
```

`decision_judge_config` is a `dict` (as above), a `DecisionJudgeConfigInput`, or
the `DecisionJudgeConfig` read back from an existing version. A question can
also be a plain `dict`, such as
`{"name": "resolved", "type": "BOOLEAN", "instructions": "..."}`. On reads,
`decision_judge_config.questions` holds the concrete
`DecisionJudgeBooleanQuestion`, `DecisionJudgeChoiceQuestion`, or
`DecisionJudgeScoreQuestion`, so narrow on `question.type`. Read questions can
be passed straight back into a new version.

### Get an Evaluator

```python
evaluator = client.evaluators.get(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
    version_id=..., # Optional, defaults to latest version
)
```

### Update an Evaluator

```python
updated = client.evaluators.update(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
    name=..., # Optional
    description=..., # Optional
)
```

### Delete an Evaluator

```python
client.evaluators.delete(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
)
```

### Evaluator Versions

```python
# List versions
versions = client.evaluators.list_versions(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
    limit=..., # Optional, defaults to 100
)

# Get a specific version
version = client.evaluators.get_version(version_id="<version-id>")

# Create a new template version
new_version = client.evaluators.create_template_version(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
    commit_message="Updated template",
    template_config=TemplateConfigInput(...),
)

# Create a new remote version (switches to a different EVALUATOR integration)
new_remote_version = client.evaluators.create_remote_version(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
    commit_message="Switch endpoint",
    integration_id="<evaluator-integration-id>",
)
```

### Create a Decision Judge Version

A new Decision Judge version replaces the whole configuration, so pass every
question the version should ask. The questions take the same shapes as in
[Create a Decision Judge Evaluator](#create-a-decision-judge-evaluator).

```python
current = client.evaluators.get(
    evaluator="<evaluator-id-or-name>",
    space="<space-id-or-name>",
).version.decision_judge_config

# Keep the current questions and append one more
new_dj_version = client.evaluators.create_decision_judge_version(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional, required when evaluator is a name
    commit_message="Add a conciseness question",
    decision_judge_config={
        "ai_integration_id": current.ai_integration_id,
        "model_name": current.model_name,
        "state_template": current.state_template,
        "questions": [
            *current.questions,
            {
                "name": "concise",
                "type": "BOOLEAN",
                "instructions": "Is the reply concise?",
            },
        ],
    },
)
```

### Delete Evaluator Versions

```python
resp = client.evaluators.delete_versions(
    evaluator="<evaluator-id-or-name>",
    space=..., # Optional
    version_ids=..., # List of version IDs to delete (1-100)
)
```

## Operations on Tasks

Use `client.tasks` to manage online evaluation tasks that run continuously or on-demand against your production data.

### List Tasks

```python
resp = client.tasks.list(
    name=..., # Optional, case-insensitive substring filter on task name
    space=..., # Optional, space ID or name
    project=..., # Optional, filter by project (name or ID)
    dataset=..., # Optional, filter by dataset (name or ID)
    task_type=..., # Optional, "TEMPLATE_EVALUATION", "CODE_EVALUATION", "RUN_EXPERIMENT" or "DECISION_JUDGE_EVALUATION"
    limit=..., # Optional, defaults to 100
)
task_list = resp.tasks
```

Without `task_type`, the list leaves out `RUN_EXPERIMENT` and `DECISION_JUDGE_EVALUATION` tasks. Pass `task_type="DECISION_JUDGE_EVALUATION"` to list Decision Judge evaluation tasks. Name lookups in `get`, `update`, `delete` and `trigger_run` find them either way.

### Create a Task

There are two task types for running evaluators, and one for server-side LLM experiments. Use the appropriate typed helper:

**Template or code evaluation task** — runs evaluators against spans from a project or experiments from a dataset.

```python
from arize.tasks.types import TaskEvaluatorInput

# Project-based, continuous template evaluation task
task = client.tasks.create_evaluation_task(
    name="Production Hallucination Check",
    task_type="TEMPLATE_EVALUATION",
    evaluators=[TaskEvaluatorInput(
        evaluator_id="<evaluator-id>",   # Required
        column_mappings={"input": "attributes.input.value"},  # Optional
    )],
    project="<project-id-or-name>",  # Required if not using dataset
    space=...,            # Optional, space ID or name
    sampling_rate=1.0,    # Optional, fraction of data to evaluate (0.0–1.0)
    is_continuous=True,   # Optional, run continuously on new data
    query_filter=...,     # Optional, filter expression for spans
)

# Dataset-based code evaluation task
task = client.tasks.create_evaluation_task(
    name="My Code Evaluator Task",
    task_type="CODE_EVALUATION",
    evaluators=[TaskEvaluatorInput(evaluator_id="<evaluator-id>")],
    dataset="<dataset-id-or-name>",   # Required if not using project
    experiment_ids=["<experiment-id>"],  # Required when using dataset
)
```

**Run experiment task** — the server drives LLM calls using the configured AI integration. No local callable is required.

```python
from arize.tasks.types import LlmGenerationRunConfig, RunConfiguration

task = client.tasks.create_run_experiment_task(
    name="GPT-4o Baseline Task",
    dataset="<dataset-id-or-name>",
    run_configuration=RunConfiguration(
        actual_instance=LlmGenerationRunConfig(
            experiment_type="LLM_GENERATION",
            ai_integration_id="<ai-integration-id>",
            model_name="gpt-4o",
            input_variable_format="F_STRING",
            messages=[
                {"role": "SYSTEM", "content": "You are a helpful assistant."},
                {"role": "USER", "content": "Answer: {question}"},
            ],
        )
    ),
    space=...,  # Optional, space ID or name
)
```

#### Create a Decision Judge Evaluation Task

A Decision Judge evaluation task runs Decision Judge evaluators on the spans of a project or on the experiments of a dataset. Provide exactly one of `project` or `dataset`. A dataset task requires `experiment_ids`, and does not accept `sampling_rate` or `is_continuous`. Every evaluator must be a Decision Judge evaluator (see [Create a Decision Judge Evaluator](#create-a-decision-judge-evaluator)). The task supports only the span shape, so `query_filters` is not accepted. The server returns 403 when Decision Judge evaluators are not enabled for the account.

```python
from arize.tasks.types import SpanEvaluatorInput

task = client.tasks.create_decision_judge_evaluation_task(
    name="Support Reply Judge",
    project="<project-id-or-name>",  # Required unless dataset is provided
    space=...,  # Optional, space ID or name, required when project or dataset is a name
    evaluators=[
        SpanEvaluatorInput(
            evaluator_id="<decision-judge-evaluator-id>",  # Required
            column_mappings={"input": "attributes.input.value"},  # Optional
        ),
    ],
    sampling_rate=0.5,  # Optional
    is_continuous=True,  # Optional
    query_filter="attributes.openinference.span.kind = 'LLM'",  # Optional
)

run = client.tasks.trigger_run(
    task=task.id,
    data_start_time=...,  # Required on the first run
    data_end_time=...,
)
run = client.tasks.wait_for_run(run_id=run.id)

# Dataset target: evaluate the runs of one or more experiments.
dataset_task = client.tasks.create_decision_judge_evaluation_task(
    name="Support Reply Judge (experiments)",
    dataset="<dataset-id-or-name>",  # Required unless project is provided
    experiment_ids=["<experiment-id>"],  # Required with dataset
    space=...,
    evaluators=[{"evaluator_id": "<decision-judge-evaluator-id>"}],
)
```

Each evaluator entry can also be a `dict` with the same fields. `update`, `trigger_run` and the run methods work on these tasks as on other evaluation tasks. `trigger_run` accepts `experiment_ids` only for a dataset task.

### Get a Task

```python
task = client.tasks.get(
    task="<task-id-or-name>",
    space=..., # Optional
)
```

### Trigger a Task Run

You can trigger an on-demand run of a task. The returned `TaskRun` will initially have `"pending"` status. The method automatically dispatches based on the task type.

```python
# Evaluation task (template_evaluation / code_evaluation)
run = client.tasks.trigger_run(
    task="<task-id-or-name>",
    space=...,                  # Optional
    data_start_time=...,        # Optional, start of data window
    data_end_time=...,          # Optional, end of data window
    max_spans=...,              # Optional, maximum spans to evaluate
    override_evaluations=...,   # Optional, re-evaluate already-evaluated spans
)

# Run experiment task — experiment_name is required
run = client.tasks.trigger_run(
    task="<task-id-or-name>",
    space=...,                  # Optional
    experiment_name="GPT-4o Baseline v2",  # Required for run_experiment tasks
    max_examples=50,            # Optional, limit number of dataset examples
    tracing_metadata={"source": "api"},  # Optional, metadata for traces
)
```

### Monitor Task Runs

```python
# List runs for a task
runs_resp = client.tasks.list_runs(
    task="<task-id-or-name>",
    space=..., # Optional
    status=..., # Optional, filter by "pending", "running", "completed", "failed", or "cancelled"
    limit=..., # Optional, defaults to 100
)

# Get a specific run
run = client.tasks.get_run(run_id="<run-id>")

# Cancel a pending or running run
cancelled_run = client.tasks.cancel_run(run_id="<run-id>")

# Wait for a run to reach a terminal state (completed, failed, cancelled, or partial_completed)
finished_run = client.tasks.wait_for_run(
    run_id="<run-id>",
    poll_interval=5.0, # Optional, seconds between polls. Defaults to 5.0
    timeout=600.0, # Optional, seconds before TimeoutError. Defaults to 600.0
)
```

## Operations on Projects

Use `client.projects` to manage projects, which are namespaces for organizing tracing data.

### List Projects

```python
from arize.projects.types import ProjectType

resp = client.projects.list(
    name=..., # Optional, case-insensitive substring filter on project name
    space=..., # Optional, space ID or name
    project_type=ProjectType.HARNESS, # Optional, omit to include all types
    limit=..., # Optional, defaults to 50
)
project_list = resp.projects
```

### Create a Project

```python
project = client.projects.create(
    name="<your-project-name>", # Must be unique within the space
    space="<space-id-or-name>",
)
```

### Get a Project

```python
project = client.projects.get(
    project="<project-id-or-name>",
    space=..., # Optional
)
```

### Update a Project

```python
project = client.projects.update(
    project="<project-id-or-name>",
    space=..., # Optional, space ID or name (required when looking up by project name)
    name="<new-project-name>", # Must be unique within the space
)
```

### Delete a Project

```python
client.projects.delete(
    project="<project-id-or-name>",
    space=..., # Optional
)
```

## Operations on Organizations

Use `client.organizations` to manage organizations in the Arize platform.

### List Organizations

```python
resp = client.organizations.list(
    name=...,   # Optional, case-insensitive substring filter on organization name
    limit=...,  # Optional, defaults to 50 (max 100)
    cursor=..., # Optional, pagination cursor from a previous response
)
org_list = resp.organizations
```

### Get an Organization

```python
org = client.organizations.get(
    organization="<organization-id-or-name>",
)
```

### Create an Organization

```python
org = client.organizations.create(
    name="<your-org-name>",  # Must be unique within the account
    description=...,         # Optional
)
```

### Update an Organization

```python
org = client.organizations.update(
    organization="<organization-id-or-name>",
    name=...,        # Optional updated name
    description=..., # Optional updated description (pass "" to clear)
)
```

### Delete an Organization

> **Warning:** This operation is irreversible. It permanently deletes the
> organization and all resources that belong to it, including all spaces
> and their contents.

```python
client.organizations.delete(
    organization="<organization-id-or-name>",
)
```

### Add a User to an Organization

Add a user to an organization (or update their role if already a member). The user must already exist in the account.

```python
from arize.organizations.types import CustomOrgRole, PredefinedOrgRole

# Predefined role (ADMIN, MEMBER, READ_ONLY, or ANNOTATOR)
membership = client.organizations.add_user(
    organization="<organization-id-or-name>",
    user_id="<user-id>",
    role=PredefinedOrgRole(name="MEMBER"),
)

# Custom RBAC role
membership = client.organizations.add_user(
    organization="<organization-id-or-name>",
    user_id="<user-id>",
    role=CustomOrgRole(id="<role-id>"),
)
```

### Remove a User from an Organization

Removes the user from the organization and all its child spaces.

```python
client.organizations.remove_user(
    organization="<organization-id-or-name>",
    user_id="<user-id>",
)
```

## Operations on Spaces

Use `client.spaces` to create, retrieve, update, delete, and manage memberships
for Arize spaces.

Space responses from list, get, create, and update include `organization_id`,
the ID of the parent organization, when the server supports this field.
Older server versions may omit it.

### List Spaces

```python
resp = client.spaces.list(
    organization_id=...,  # Optional, filter to a specific organization
    name=...,             # Optional, case-insensitive substring filter
    limit=...,            # Optional, defaults to 50 (max 100)
    cursor=...,           # Optional, pagination cursor from a previous response
)
space_list = resp.spaces
```

Omit `organization_id` to list accessible spaces from all organizations. The SDK
sends this value as the REST query parameter `org_id`.

### Get a Space

Accepts either a space name or ID.

```python
space = client.spaces.get(space="<space-id-or-name>")
```

### Create a Space

```python
space = client.spaces.create(
    name="my-space",
    organization_id="<org-id>",
    description="optional description",
    is_private=True,  # omit or set False for a public space (default)
)
```

Private spaces are visible only to their members and account/org/space admins.
A warning is logged when `is_private=True` to remind you to add members before
the space becomes inaccessible to other users.

### Update a Space

Omitted fields preserve their current values. Pass `None` or `""` to clear the
description. The name and visibility require a string and boolean, respectively,
when supplied.

```python
space = client.spaces.update(
    space="<space-id-or-name>",
    name="new-name",           # Optional
    description="new desc",    # Optional
    is_private=False,          # Optional
)
```

### Delete a Space

Irreversible — removes the space and all child resources (projects, datasets,
monitors, dashboards, custom metrics, etc.).

```python
client.spaces.delete(space="<space-id-or-name>")
```

### Add a User to a Space

Add a user to a space (or update their role if already a member). The user must already be a member of the space's parent organization.

```python
from arize.spaces.types import CustomSpaceRole, PredefinedSpaceRole

# Predefined role (ADMIN, MEMBER, READ_ONLY, or ANNOTATOR)
membership = client.spaces.add_user(
    space="<space-id-or-name>",
    user_id="<user-id>",
    role=PredefinedSpaceRole(name="MEMBER"),
)

# Custom RBAC role
membership = client.spaces.add_user(
    space="<space-id-or-name>",
    user_id="<user-id>",
    role=CustomSpaceRole(id="<role-id>"),
)
```

### List Space Users

> **Note:** This endpoint is in ALPHA and may change without notice.

List users with access to a space and the roles that grant them access. Results are ordered by
creation time, oldest first, with user ID as a tiebreaker. The opaque pagination cursor
tracks both values.

```python
cursor = None
while True:
    resp = client.spaces.list_users(space="<space-id-or-name>", cursor=cursor)
    for user in resp.users:
        print(user)
    if not resp.pagination.has_more:
        break
    cursor = resp.pagination.next_cursor
```

### Remove a User from a Space

```python
client.spaces.remove_user(
    space="<space-id-or-name>",
    user_id="<user-id>",
)
```

## Operations on Users

Use `client.users` to manage users in the Arize platform.

> **Note:** Unlike organizations, users are identified by opaque ID only — not by
> name. User display names are not unique within an account, so all methods require
> the user's ID.

### List Users

```python
resp = client.users.list(
    email=...,   # Optional, case-insensitive partial match on email
    status=...,  # Optional, list of statuses: "ACTIVE", "INVITED", "EXPIRED"
    limit=...,   # Optional, defaults to 50 (max 100)
    cursor=...,  # Optional, pagination cursor from a previous response
)
user_list = resp.users
```

### Get a User

Accepts either a user ID or an email address. When an email is provided, it
is resolved to the matching user (returns `None` if no match is found).

```python
# by ID
user = client.users.get(user="<user-id>")

# by email
user = client.users.get(user="jane.smith@example.com")
```

### Create a User

```python
from arize.users.types import PredefinedUserRole

user = client.users.create(
    name="Jane Smith",
    email="jane.smith@example.com",
    role=PredefinedUserRole(name="MEMBER"),  # ADMIN, MEMBER, ANNOTATOR
    invite_mode="EMAIL_LINK",  # NONE, EMAIL_LINK, TEMPORARY_PASSWORD
)
```

### Update a User

```python
user = client.users.update(
    user_id="<user-id>",
    name=...,         # Optional updated display name
    is_developer=..., # Optional, grant or revoke developer permissions
)
```

### Delete a User

> **Warning:** This operation soft-deletes the user and cascades to
> organization memberships, space memberships, API keys, and role bindings.

```python
client.users.delete(
    user_id="<user-id>",
)
```

### Bulk Delete Users

> **Note:** This is a beta endpoint. Enable it via the pre-release opt-in.

Delete multiple users in a single call by ID, by email, or both. Returns a list of
`BulkUserDeletionResult` objects recording the outcome of each attempt.

```python
from arize import ArizeClient, BulkUserDeletionResult

client = ArizeClient(api_key=API_KEY)

results = client.users.bulk_delete(
    user_ids=["usr_abc123", "usr_def456"],   # Optional
    emails=["alice@example.com"],             # Optional — resolved to IDs automatically
)

for result in results:
    print(result.id, result.status, result.error)
```

Each `BulkUserDeletionResult` has:

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | User ID, or the email if the user could not be resolved |
| `status` | `DeletionStatus` | `"deleted"`, `"not_found"`, or `"failed"` |
| `error` | `str \| None` | Error message when `status` is `"not_found"` or `"failed"` |

### Resend a User Invitation

```python
client.users.resend_invitation(
    user_id="<user-id>",  # Must be in "INVITED" status
)
```

### Reset a User's Password

Triggers a password-reset email. The user must authenticate via password (not SSO/SAML) and must have already verified their account.

```python
client.users.reset_password(
    user_id="<user-id>",
)
```

## Operations on API Keys

Use `client.api_keys` to manage API keys in the Arize platform. Two key types are supported: **user** keys (authenticate as the creating user) and **service** keys (authenticate as a dedicated service account).

> **Note:** The raw key value is only returned at creation time. Store it securely.

### List API Keys

```python
resp = client.api_keys.list(
    key_type=...,  # Optional, "USER" or "SERVICE"
    status=...,    # Optional, "ACTIVE", "EXPIRED", or "REVOKED"
    space=...,     # Optional, space ID or name (filters to service keys for that space)
    user_id=...,   # Optional, filter by user (admin only for user keys)
    limit=...,     # Optional, defaults to 50 (max 100)
    cursor=...,    # Optional, pagination cursor from a previous response
)
api_key_list = resp.api_keys
```

### Create an API Key

Creates a user-type key that authenticates as the creating user. For service keys, use `create_service_key()` instead.

```python
created = client.api_keys.create(
    name="my-api-key",
    description=...,  # Optional
    expires_at=...,   # Optional, must be a future timestamp
)
raw_key = created.key  # Store this securely — only returned once
```

### Create a Service Key

Creates a service-type key backed by a dedicated bot user. Account Admin keys can pass `orgs=[]` and inherit access to all organizations and spaces. Other roles require organization and space bindings. All roles must be at or below the caller's own privilege level.

```python
from arize.api_keys.types import OrgBinding, SpaceBinding, UserRoleAssignmentRequest

account_key = client.api_keys.create_service_key(
    name="account-admin",
    orgs=[],
    account_role=UserRoleAssignmentRequest.from_dict(
        {"type": "PREDEFINED", "name": "ADMIN"}
    ),
)

created = client.api_keys.create_service_key(
    name="my-service-key",
    orgs=[OrgBinding(
        org_id="<organization-id>",
        spaces=[SpaceBinding(space="<space-id-or-name>")],
    )],
    description=...,  # Optional
    expires_at=...,   # Optional
)
raw_key = created.key  # Store this securely — only returned once
```

### Revoke an API Key

Sets the key's status to `revoked` and deactivates it immediately. Revoking an already-revoked key is a no-op and still succeeds. Returns `None` on success.

```python
client.api_keys.revoke(
    api_key_id="<api-key-id>",
)
```

### Refresh an API Key

Atomically revokes the old key and issues a replacement with the same name, description, type, and scope. 

Use `grace_period_seconds` to keep the old key valid briefly while your
services rotate to the new key.

```python
refreshed = client.api_keys.refresh(
    api_key_id="<api-key-id>",
    expires_at=...,  # Optional, new expiration for the replacement key
    grace_period_seconds=...,  # Optional, old key remains valid for N seconds
)
new_raw_key = refreshed.key  # Store securely — only returned once
```

Common patterns:

```python
# Immediate invalidation of old key (default)
refreshed = client.api_keys.refresh(api_key_id="<api-key-id>")

# Graceful rotation window (old key valid for 5 minutes)
refreshed = client.api_keys.refresh(
    api_key_id="<api-key-id>",
    grace_period_seconds=300,
)

# Graceful rotation + expiry on the replacement key
refreshed = client.api_keys.refresh(
    api_key_id="<api-key-id>",
    expires_at=...,
    grace_period_seconds=300,
)
```

Notes:
- `expires_at` applies to the replacement key.
- `grace_period_seconds` applies to the old key.
- Refreshing a deleted or already expired key returns an error.

## Operations on Dashboards

Use `client.dashboards` to manage dashboards and the widgets on them. Dashboards and widgets are addressed by ID.

> **Note:** `update` and `update_widget` are beta endpoints and may change without notice.

### List Dashboards

```python
resp = client.dashboards.list(
    name=...,         # Optional, case-insensitive substring filter
    space=...,        # Optional, space ID or name
    status=...,       # Optional, DashboardStatus.ACTIVE (default) or DashboardStatus.INACTIVE
    sort_column=...,  # Optional, "NAME" or "CREATED_AT"
    sort_dir=...,     # Optional, "ASC" or "DESC"
    limit=...,        # Optional, defaults to 50 (max 100)
    cursor=...,       # Optional, pagination cursor from a previous response
)
dashboard_list = resp.dashboards
```

### Create a Dashboard

Creates an empty, active dashboard. Add widgets with `create_widget()`.

```python
dashboard = client.dashboards.create(
    name="Production Overview",
    space="<space-id-or-name>",
    timezone=...,                      # Optional, e.g. "America/Los_Angeles"
    start_time=...,                    # Optional, required when time_range_key="custom"
    end_time=...,                      # Optional, required when time_range_key="custom"
    time_series_data_granularity=...,  # Optional, e.g. "hour"
    time_range_key=...,                # Optional, "15m" | "1h" | "12h" | "1d" | "7d" | "14d" | "1mo" | "3mo" | "6mo" | "custom"
)
```

### Get a Dashboard

```python
dashboard = client.dashboards.get(dashboard_id="<dashboard-id>")
widgets = dashboard.widgets  # Published widget summaries
```

### Update a Dashboard

Only the fields you pass are changed. Pass `None` for `timezone`, `start_time`, `end_time`, or `time_series_data_granularity` to clear it. `time_range_key` cannot be cleared; it can only be set to a new value, and a `None` value is not sent.

```python
dashboard = client.dashboards.update(
    dashboard_id="<dashboard-id>",
    name=...,             # Optional
    timezone=...,         # Optional, None clears it
    start_time=...,       # Optional, None clears it
    end_time=...,         # Optional, None clears it
    time_series_data_granularity=...,  # Optional, None clears it
    time_range_key=...,   # Optional, cannot be cleared (None is not sent)
)
```

### Delete a Dashboard

Returns `None` on success.

```python
client.dashboards.delete(dashboard_id="<dashboard-id>")
```

### List Dashboard Widgets

Returns widget summaries. Use `get_widget()` for a widget's full configuration.

```python
resp = client.dashboards.list_widgets(
    dashboard_id="<dashboard-id>",
    widget_type=...,      # Optional, WidgetType, e.g. WidgetType.LINE_CHART
    creation_status=...,  # Optional, WidgetCreationStatus.PUBLISHED (default) or WidgetCreationStatus.DRAFT
    limit=...,            # Optional, defaults to 50 (max 100)
    cursor=...,           # Optional, pagination cursor from a previous response
)
widget_list = resp.widgets
```

### Create a Dashboard Widget

Pass the request model that matches the widget type: `CreateLineChartWidgetRequest`, `CreateBarChartWidgetRequest`, `CreateStatisticWidgetRequest`, `CreateTextWidgetRequest`, `CreatePivotTableWidgetRequest`, or `CreateExperimentChartWidgetRequest`. These are importable from `arize.dashboards.types`, along with the nested types used to build them (`LineChartPlotCreateRequest`, `BarChartPlotCreateRequest`, `PivotTableColumnCreateRequest`, `CreateWidgetFilter`, `CreateDatasetSource`, and the experiment chart plot types).

The create, update, and nested request models reject unknown fields at construction with a `pydantic.ValidationError`. Nested models passed to a request as plain dictionaries are not checked, so build them with the exported classes. Union-typed fields, such as experiment chart `plots` and dataset `source_fields`, must hold a wrapper (`ExperimentChartPlotCreateRequest`, `CreateWidgetSourceField`) around one concrete variant, passed positionally. A plain dictionary or keyword arguments given to the wrapper serialize as `null`.

```python
from arize.dashboards.types import (
    CreateExperimentChartWidgetRequest,
    ExperimentChartPlotCreateRequest,
    ExperimentChartPlotCreateRequestOneOf,
    UpdateExperimentChartWidgetRequest,
)

plot = ExperimentChartPlotCreateRequest(
    ExperimentChartPlotCreateRequestOneOf(
        dataset_id="<dataset-id>",
        evaluation_metric="accuracy",
        title="Accuracy",
        position=0,
    )
)

widget = client.dashboards.create_widget(
    dashboard_id="<dashboard-id>",
    widget=CreateExperimentChartWidgetRequest(
        type="EXPERIMENT_CHART", title="Experiment accuracy", plots=[plot]
    ),
)

# Supplied plots replace the existing plots in full.
client.dashboards.update_widget(
    dashboard_id="<dashboard-id>",
    widget_id=widget.id,
    widget=UpdateExperimentChartWidgetRequest(plots=[plot]),
)
```

```python
from arize.dashboards.types import CreateTextWidgetRequest

widget = client.dashboards.create_widget(
    dashboard_id="<dashboard-id>",
    widget=CreateTextWidgetRequest(
        type="TEXT",
        title="Investigation notes",
        content="## Findings\nReview the latest evaluation results.",
    ),
)
```

### Get a Dashboard Widget

```python
widget = client.dashboards.get_widget(
    dashboard_id="<dashboard-id>",
    widget_id="<widget-id>",
)
```

### Update a Dashboard Widget

Pass the `Update*WidgetRequest` model that matches the widget's saved type. Omitted fields keep their current values; supplied arrays and nested configurations replace the existing values in full. A misspelled field such as `UpdateTextWidgetRequest(tytle=...)` raises a `pydantic.ValidationError` instead of sending an empty update.

```python
from arize.dashboards.types import UpdateTextWidgetRequest

widget = client.dashboards.update_widget(
    dashboard_id="<dashboard-id>",
    widget_id="<widget-id>",
    widget=UpdateTextWidgetRequest(title="Evaluation summary"),
)
```

### Delete a Dashboard Widget

Returns `None` on success.

```python
client.dashboards.delete_widget(
    dashboard_id="<dashboard-id>",
    widget_id="<widget-id>",
)
```

## Operations on Alignment

Use `client.alignment` to measure how closely an evaluator's labels match human annotations on a dataset. An alignment task names the dataset, the judge label column, the annotation column and the alignment function. An alignment run is one score computed with that task for one evaluator version over one dataset version.

> **Note:** Alignment is a **beta** endpoint and may change without notice.

### List Alignment Tasks

```python
resp = client.alignment.list_tasks(
    dataset_id="<dataset-id>",
    limit=..., # Optional, defaults to 50
    cursor=..., # Optional
)
tasks = resp.alignment_tasks
```

### Create an Alignment Task

Creating a task is an upsert on the (dataset, judge label column, annotation column, alignment function) tuple; the name does not affect identity. Passing a new name for an existing tuple returns the existing task with its original name rather than renaming it.

```python
from arize.alignment.types import AlignmentFunction

task = client.alignment.create_task(
    dataset_id="<dataset-id>",
    name="Hallucination judge alignment",
    judge_label_column="eval.hallucination.label",
    annotation_column="annotation.hallucination.label",
    alignment_function=AlignmentFunction.EXACT_MATCH, # Optional, defaults to EXACT_MATCH
)
```

### Get an Alignment Task

```python
task = client.alignment.get_task(alignment_task_id="<alignment-task-id>")
```

### Create an Alignment Run

Scoring is synchronous, so the returned run already carries its `score`.

- A null `score` means no row had both a judge label and a human annotation, so nothing was measured. A null `score` is not the same as 0: 0 means rows were compared and none agreed. Never treat a null `score` as 0. In Python, null is `None`.
- Read `score` together with `comparable_row_count`: a high `score` over a small `comparable_row_count` is not meaningful.
- A `FAILED` run always has a null `score`, a null `comparable_row_count` and a `failed_reason`. It is still a successfully created run, not a request error, so check `status` on every run.
- Runs are immutable; scoring again creates a new run.
- Scores are comparable only within one alignment task; a different column pair is a different scale.

```python
from arize.alignment.types import (
    AlignmentPredictedEntity,
    AlignmentPredictedEntityType,
    AlignmentRunStatus,
)

run = client.alignment.create_run(
    alignment_task_id=task.id,
    evaluator_version_id="<evaluator-version-id>",
    dataset_version_id="<dataset-version-id>",
    predicted_entity=AlignmentPredictedEntity(
        id="<dataset-version-id>",
        entity_type=AlignmentPredictedEntityType.DATASET_VERSION,
    ),
)

if run.status == AlignmentRunStatus.FAILED:
    print(run.failed_reason)
elif run.score is None:
    print("Nothing to compare: no row had both a judge label and an annotation")
else:
    print(f"{run.score:.2%} agreement over {run.comparable_row_count} rows")
```

### List Alignment Runs

Keep `evaluator_id` identical across a pagination sequence: a cursor records only a position, so changing the filter mid-sequence silently returns the new filter's results.

```python
resp = client.alignment.list_runs(
    alignment_task_id="<alignment-task-id>",
    evaluator_id=..., # Optional, only runs that scored this evaluator's versions
    limit=..., # Optional, defaults to 50
    cursor=..., # Optional
)
runs = resp.alignment_runs
```

## Operations on Annotation Configs

Use `client.annotation_configs` to manage annotation configurations that define scoring schemas for human feedback.

### List Annotation Configs

```python
resp = client.annotation_configs.list(
    name=..., # Optional, case-insensitive substring filter
    space=..., # Optional, space ID or name
    limit=..., # Optional, defaults to 100
)
config_list = resp.annotation_configs
```

### Create an Annotation Config

Three config types are supported: continuous (a numeric score in a range), categorical (a fixed set of labeled values), and freeform (open-ended text with no scale). Use whichever `create_*` method matches the config type you want.

```python
from arize.annotation_configs.types import CategoricalAnnotationValue, OptimizationDirection

# Continuous (numeric) annotation config
config = client.annotation_configs.create_continuous(
    name="quality-score",
    space="<space-id-or-name>",
    minimum_score=0.0,
    maximum_score=1.0,
    optimization_direction=OptimizationDirection.MAXIMIZE,
)

# Categorical annotation config
config = client.annotation_configs.create_categorical(
    name="correctness",
    space="<space-id-or-name>",
    values=[
        CategoricalAnnotationValue(label="correct", score=1),
        CategoricalAnnotationValue(label="incorrect", score=0),
    ],
    optimization_direction=OptimizationDirection.MAXIMIZE,
)

# Freeform (open-ended text) annotation config
config = client.annotation_configs.create_freeform(
    name="reviewer-notes",
    space="<space-id-or-name>",
)
```

### Get an Annotation Config

```python
config = client.annotation_configs.get(
    annotation_config="<config-id-or-name>",
    space=..., # Optional
)
```

### Update an Annotation Config

Only the fields you pass are changed; omitted fields are left unchanged. Use
the method matching the stored config's type, since the config type is immutable.

```python
from arize.annotation_configs.types import CategoricalAnnotationValue, OptimizationDirection

# Rename a freeform config
config = client.annotation_configs.update_freeform(
    annotation_config="<config-id-or-name>",
    space=..., # Optional, required when passing a name
    name="renamed-config",
)

# Replace the label set of a categorical config
config = client.annotation_configs.update_categorical(
    annotation_config="<config-id-or-name>",
    values=[
        CategoricalAnnotationValue(label="good", score=1),
        CategoricalAnnotationValue(label="bad", score=0),
    ],
    optimization_direction=OptimizationDirection.MAXIMIZE,
)

# Adjust the score bounds of a continuous config
config = client.annotation_configs.update_continuous(
    annotation_config="<config-id-or-name>",
    minimum_score=0.0,
    maximum_score=10.0,
)
```

### Delete an Annotation Config

```python
client.annotation_configs.delete(
    annotation_config="<config-id-or-name>",
    space=..., # Optional
)
```

## Operations on Resource Restrictions

Use `client.resource_restrictions` to manage resource restrictions. Restricting a resource prevents roles bound at higher hierarchy levels (space, org, account) from granting access to it — access must be granted directly on the resource. Only space admins or users with the `PROJECT_RESTRICT` permission can manage restrictions. Currently only `PROJECT` resources are supported.

### List Resource Restrictions

You can list all resource restrictions that you are permitted to manage using `client.resource_restrictions.list()`. You can use the `limit` parameter to specify the maximum number of restrictions desired per page and you can specify `resource_type` to filter by resource type (currently only `PROJECT` is supported). You can use `cursor` for pagination, pass `pagination.next_cursor` from a previous response. Results are authorization-filtered after each page is fetched, so a page may contain fewer items than `limit` (or none) while `pagination.has_more` is still `True`; keep paging until `pagination.has_more` is `False`.

```python
from arize.resource_restrictions.types import ResourceRestrictionType

resp = client.resource_restrictions.list(
    resource_type=ResourceRestrictionType.PROJECT, # Optional filter
    limit=..., # Optional, defaults to 50
    cursor=..., # Optional, pagination cursor from a previous response
)
```

### Restrict a Resource

Idempotent. Restricting an already-restricted resource returns the existing restriction without error.

```python
restriction = client.resource_restrictions.restrict(
    resource_id="<project-id>",
)
```

### Unrestrict a Resource

```python
client.resource_restrictions.unrestrict(
    resource_id="<project-id>",
)
```

## Operations on Integrations

Use the stable `client.integrations` API to configure LLM providers, agent replay endpoints, and remote evaluator endpoints. Agent and evaluator integrations share a name namespace within the account. When getting or deleting an integration by name, pass its `integration_type`. You can also filter a name lookup by `space`.

> **Note:** `client.integrations` replaces the removed `client.ai_integrations`.

To verify a saved provider configuration, see [Test a Saved LLM Integration](#test-a-saved-llm-integration).

If you use the alpha `create_llm` or `update_llm` methods, switch to the provider-specific methods before upgrading. For example, use `create_openai_llm_integration` and `update_openai_llm_integration` for OpenAI. The provider-specific method takes that provider's options directly.

### List Integrations

The default list includes LLM and agent integrations. To list remote evaluator endpoints, pass `integration_type=IntegrationType.EVALUATOR` on an account with remote evaluators enabled.

```python
from arize.integrations.types import IntegrationType

resp = client.integrations.list(
    integration_type=..., # Optional, IntegrationType.LLM, .AGENT, or .EVALUATOR
    provider=..., # Optional, e.g. LlmIntegrationProvider.CLOUDFLARE (implies LLM)
    name=..., # Optional, case-insensitive substring filter
    space=..., # Optional, space ID or name (visibility filter)
    limit=..., # Optional, defaults to 50
    cursor=..., # Optional, pagination cursor from a previous response
)
integration_list = resp.integrations
```

`TYPE_SAFE_AI`, `PERPLEXITY`, and `CLOUDFLARE` integrations are used only by
Decision Judge evaluators. Listing any of these providers or Azure OpenAI
requires an explicit `provider` filter.

### Get an Integration

```python
from arize.integrations.types import IntegrationType

integration = client.integrations.get(
    integration="<integration-id-or-name>",
    integration_type=IntegrationType.LLM, # Required to resolve a name; not needed for an ID
    space=..., # Optional, visibility filter
)
```

### Test a Saved LLM Integration

Pass the integration and space by ID or name, and choose the provider model to call.
Arize uses the integration's saved credentials and configuration. Check the result
for provider failures, including failures returned with HTTP 200. An HTTP error from
the Arize API raises `ApiException`.

```python
result = client.integrations.test(
    integration="my-openai-integration",
    space="my-space",
    model="gpt-4o",
)
if not result.success:
    print(result.error_message)
```

### Create an LLM Integration

LLM integrations configure access to a model provider. Use the
`create_<provider>_llm_integration` method for the provider you want. Each
method takes the required and optional parameters for that provider.

```python
integration = client.integrations.create_openai_llm_integration(
    name="my-openai-integration",
    api_key="<your-provider-api-key>",
)
```

| Provider | Create | Update |
| --- | --- | --- |
| OpenAI | `create_openai_llm_integration` | `update_openai_llm_integration` |
| Azure OpenAI | `create_azure_openai_llm_integration` | `update_azure_openai_llm_integration` |
| Anthropic | `create_anthropic_llm_integration` | `update_anthropic_llm_integration` |
| Gemini | `create_gemini_llm_integration` | `update_gemini_llm_integration` |
| AWS Bedrock | `create_aws_bedrock_llm_integration` | `update_aws_bedrock_llm_integration` |
| Custom | `create_custom_llm_integration` | `update_custom_llm_integration` |
| Vertex AI | `create_vertex_ai_llm_integration` | `update_vertex_ai_llm_integration` |
| NVIDIA NIM | `create_nvidia_nim_llm_integration` | `update_nvidia_nim_llm_integration` |
| LiteLLM | `create_litellm_llm_integration` | `update_litellm_llm_integration` |
| Fireworks | `create_fireworks_llm_integration` | `update_fireworks_llm_integration` |
| Together AI | `create_together_ai_llm_integration` | `update_together_ai_llm_integration` |
| DeepSeek | `create_deepseek_llm_integration` | `update_deepseek_llm_integration` |
| TypeSafe AI | `create_typesafe_ai_llm_integration` | `update_typesafe_ai_llm_integration` |
| Perplexity | `create_perplexity_llm_integration` | `update_perplexity_llm_integration` |
| Cloudflare | `create_cloudflare_llm_integration` | `update_cloudflare_llm_integration` |

To migrate a `create_llm` call, choose `create_<provider>_llm_integration` and
pass the provider's config fields as keyword arguments.

The SDK raises `arize.integrations.types.IntegrationValidationError`, a subclass
of `ValueError`, for invalid provider inputs or empty updates before making a
request. The message identifies the validation failure.

For Bedrock and Custom, the helpers accept concrete auth models from
`arize.integrations.types`, such as `CreateAwsBedrockDefaultAuth` and
`CreateCustomOauth2ClientCredentialsAuth`. They also accept the generated
`CreateAwsBedrockAuth` and `CreateCustomAuth` wrappers.
For Custom, setting `auth` replaces the stored authentication. You can pass
`api_key=None` alongside `auth` when switching from an API key to OAuth.

A custom endpoint that requires mTLS takes a client certificate and its private key in PEM. Arize presents it to the model endpoint, the OAuth token endpoint, or both, and returns only its metadata on read.

```python
from arize.integrations.types import (
    CreateClientCertificateInput,
    UpdateClientCertificateInput,
)

integration = client.integrations.create_custom_llm_integration(
    name="my-mtls-endpoint",
    base_url="https://llm.internal.example.com/v1",
    api_key="<endpoint-api-key>",
    model_names=["my-model"],
    client_certificate=CreateClientCertificateInput(
        certificate_pem=cert_pem,
        private_key_pem=key_pem,
        apply_to_token_endpoint=False,
        apply_to_model_endpoint=True,
    ),
)

# Change only the scopes by leaving out the PEM fields.
client.integrations.update_custom_llm_integration(
    integration=integration.id,
    client_certificate=UpdateClientCertificateInput(
        apply_to_token_endpoint=False,
        apply_to_model_endpoint=True,
    ),
)

# Pass None to remove the certificate.
client.integrations.update_custom_llm_integration(
    integration=integration.id,
    client_certificate=None,
)
```

Rejected material raises `ApiException`. `client_certificate_error_code` reads why:

```python
from arize import ApiException
from arize.integrations.errors import client_certificate_error_code

try:
    client.integrations.create_custom_llm_integration(...)
except ApiException as error:
    code = client_certificate_error_code(error)  # e.g. ClientCertificateErrorCode.EXPIRED
```

#### Configure an Azure OpenAI Integration

Supply the Azure OpenAI endpoint URL. Provide at least one deployment name or
set `is_default_models_enabled=True` to use the default model catalog. You can
omit `api_key` and `headers` when creating the integration.

```python
from arize.integrations.types import LlmIntegrationProvider

integration = client.integrations.create_azure_openai_llm_integration(
    name="my-azure-openai-integration",
    base_url="https://my-resource.openai.azure.com",
    api_key="<azure-openai-api-key>",
    model_names=["my-deployment"],
)

azure_integrations = client.integrations.list(
    provider=LlmIntegrationProvider.AZURE_OPEN_AI,
)

client.integrations.update_azure_openai_llm_integration(
    integration=integration.id,
    base_url="https://new-resource.openai.azure.com",
    api_key="<new-azure-openai-api-key>",
    headers=None,
)
```

When updating, omit fields to keep their values and pass `None` to clear
`api_key` or `headers`. When changing the endpoint URL, re-enter or clear stored
credentials. Older Azure OpenAI integrations without a URL require one on
update. The integration must retain at least one model source.

### Create a Decision Judge Integration

TypeSafe AI, Perplexity, and Cloudflare integrations are used only by
[Decision Judge evaluators](#create-a-decision-judge-evaluator). They take an
API key (and the 32-character `account_id` for Cloudflare), with no base URL,
headers, or model list. Creating one returns `400` when that provider is not
enabled for the account.

```python
type_safe_ai = client.integrations.create_typesafe_ai_llm_integration(
    name="my-type-safe-ai",
    api_key="<api-key>",
)
perplexity = client.integrations.create_perplexity_llm_integration(
    name="my-perplexity",
    api_key="<api-key>",
)
cloudflare = client.integrations.create_cloudflare_llm_integration(
    name="my-cloudflare",
    api_key="<cloudflare-api-token>",
    account_id="<32-character-account-id>",
)

# Rotate the key or move to another Cloudflare account. These keys cannot be cleared.
client.integrations.update_cloudflare_llm_integration(
    integration=cloudflare.id,
    api_key="<new-api-token>",
    account_id="<new-32-character-account-id>",
)
```

### Create an Agent Integration

Agent integrations connect a customer-hosted agent exposed at an HTTPS endpoint.

```python
from arize.integrations.types import CreateAgentRequestPresetInput

integration = client.integrations.create_agent(
    name="my-agent", # Unique among active agent and evaluator integrations
    endpoint="https://my-agent.example.com/replay", # Validated for SSRF server-side
    input_schema={
        "type": "object",
        "properties": {"input": {"type": "string"}},
        "required": ["input"],
    },
    description=..., # Optional
    headers=..., # Optional, custom headers (encrypted at rest, never returned)
    request_presets=[ # Optional, list of CreateAgentRequestPresetInput
        CreateAgentRequestPresetInput(name="default", config={"input": "hello"}),
    ],
    scopings=..., # Optional, visibility scoping rules
)
```

### Create an Evaluator Integration

Register a public HTTPS endpoint on an account with remote evaluators enabled.
Use a Draft-07 object schema for the evaluation request. The top-level field
`arize_metadata` is reserved, and the schema must fit within 64 KiB.

```python
import os

integration = client.integrations.create_evaluator(
    name="response-quality",
    endpoint="https://eval.example.com/evaluate",
    input_schema={"type": "object", "properties": {"output": {"type": "string"}}},
    headers={"Authorization": os.environ["EVALUATOR_AUTHORIZATION"]},
)
```

Headers are write-only. Read `integration.config.has_headers` to check whether
any are stored. Pass `integration.id` when creating a [remote evaluator](#create-a-remote-evaluator).

### Update an Evaluator Integration

Supply the integration by ID or name. A header map replaces all stored headers.
Omit `headers` to keep them when the endpoint stays the same. When changing
the endpoint with headers already configured, supply headers for the new
endpoint or explicitly clear the old ones.

```python
client.integrations.update_evaluator(
    integration="response-quality",
    endpoint="https://eval.example.com/v2/evaluate",
    headers={"Authorization": os.environ["NEW_EVALUATOR_AUTHORIZATION"]},
)
```

To clear stored headers, pass `None` or an empty map.

```python
client.integrations.update_evaluator(integration="response-quality", headers=None)
```

### Update an Integration

Use `update_<provider>_llm_integration` for an LLM integration,
`update_agent` for an agent integration, or `update_evaluator` for an evaluator integration. Supply at least one field to change.
Omitted fields retain their values. Pass `None` to clear an optional key for
Azure OpenAI, Custom, or NVIDIA NIM, revert Anthropic or NVIDIA NIM to the
default endpoint, or remove request headers from Azure OpenAI, Custom,
NVIDIA NIM, or LiteLLM. Supply a nonblank value when replacing a credential or
a URL. An `auth` update for
Bedrock or Custom replaces the stored authentication settings. To migrate an
`update_llm` call, choose the helper that matches the stored provider. If you
only have the integration ID or name, call `get` first and read
`integration.config.actual_instance.provider` from the result. When resolving
by name, pass `integration_type=IntegrationType.LLM` to `get`.

```python
# Rotate the key for an OpenAI integration.
integration = client.integrations.update_openai_llm_integration(
    integration="<integration-id-or-name>",
    api_key="<new-api-key>",
)

# Update an agent integration
integration = client.integrations.update_agent(
    integration="<integration-id-or-name>",
    space=..., # Optional
    name=..., # Optional
    description=..., # Optional, pass None to clear
    endpoint=..., # Optional
    input_schema=..., # Optional
    headers=..., # Optional, pass None to clear
    request_presets=..., # Optional, replaces existing presets (matched by name)
)
```

### Delete an Integration

An evaluator integration referenced by an active remote evaluator returns HTTP 409 on deletion. Repoint or delete the referencing evaluator first.

```python
from arize.integrations.types import IntegrationType

client.integrations.delete(
    integration="<integration-id-or-name>",
    integration_type=IntegrationType.AGENT, # Required to resolve a name; not needed for an ID
    space=..., # Optional
)
```

# SDK Configuration

## Logging

### In Code

You can use `configure_logging` to set up the logging behavior of the Arize package to your needs.

```python
from arize.logging import configure_logging

configure_logging(
    level=..., # Defaults to logging.INFO
    structured=..., # if True, emit JSON logs. Defaults to False
)
```

### Via Environment Variables

Configure the same options as the section above, via:

```python
import os

# Whether or not you want to disable logging altogether
os.environ["ARIZE_LOG_ENABLE"] = "true"
# Set up the logging level
os.environ["ARIZE_LOG_LEVEL"] = "debug"
# Whether or not you want structured JSON logs
os.environ["ARIZE_LOG_STRUCTURED"] = "false"
```

The default behavior of Arize's logs is: enabled, `INFO` level, and not structured.

## Caching

When downloading big segments of data from Arize, such as a `Dataset` with all of its examples, the SDK will cache the file in `parquet` format under `~/.arize/cache/datasets/dataset_<updated_at_timestamp>.parquet`.

### In Code

You can disable caching via the `enable_caching` parameter when instantiating the client, and also edit the "arize directory":

```python
client = ArizeClient(
    enable_caching=False, # Optional parameter, defaults to True
    arize_directory="my-desired-directory", # Optional parameter, defaults to ~/.arize
)
```

### Via Environment Variables

You can also configure the above via:

```python
import os

# Whether or not you want to disable caching
os.environ["ARIZE_ENABLE_CACHING"] = "true"
# Where you want the SDK to store the files
os.environ["ARIZE_DIRECTORY"] = "~/.arize"
```

### Clean the cache

To clean the cache you can directly `rm` the files or directory. In addition, the client has the option to help with that as well using `client.clear_cache()`, which will delete the `cache/` directory inside the _arize directory_ (defaults to `~/.arize`).

## Custom Endpoints, Proxies, and On-Prem

Use these parameters when connecting through a proxy, a custom on-prem gateway, or
a Private Connect setup where all traffic is routed through a single host/port.

### Single host and port

`single_host` and `single_port` override **all** endpoint hosts and ports at once —
REST API, OTLP, and Arrow Flight. This is the typical pattern for an on-prem proxy
that terminates connections on one address:

```python
from arize import ArizeClient

client = ArizeClient(
    api_key=API_KEY,
    single_host="my-proxy.internal",
    single_port=4040,
    api_scheme="http",   # set to "http" if the proxy uses plain HTTP
    otlp_scheme="http",
    request_verify=False,  # disable SSL verification for self-signed certs
)
```

For `localhost` (common during development):

```python
client = ArizeClient(
    api_key=API_KEY,
    single_host="localhost",
    single_port=4040,
    api_scheme="http",
    otlp_scheme="http",
)
```

### Per-endpoint ports

If each protocol needs a different port, set them individually:

```python
client = ArizeClient(
    api_key=API_KEY,
    api_host="api.internal",
    api_port=8080,         # REST API port
    otlp_host="otel.internal",
    otlp_port=4318,        # OTLP port
    flight_host="flight.internal",
    flight_port=9443,      # Arrow Flight port
)
```

### SSL certificate verification

Set `request_verify=False` to disable TLS certificate verification (e.g. for
self-signed certificates in dev). For **production on-prem** deployments where a
reverse proxy presents its own corporate CA certificate, supply the CA bundle path
instead of disabling verification entirely:

```python
# Disable verification (dev only)
client = ArizeClient(api_key=API_KEY, request_verify=False)

# Provide a custom CA bundle (recommended for on-prem)
client = ArizeClient(
    api_key=API_KEY,
    single_host="my-proxy.internal",
    single_port=4040,
    ssl_ca_cert="/etc/ssl/certs/corp-ca-bundle.crt",
)
```

`ssl_ca_cert` applies to **every transport**: REST API, file uploads, record
streaming, OTLP (gRPC) export from experiments, and Apache Arrow Flight. With
`request_verify=False`, verification stays off even when `ssl_ca_cert` is set.

The `ssl_ca_cert` field reads the first set environment variable from
`ARIZE_SSL_CA_CERT` → `REQUESTS_CA_BUNDLE` → `SSL_CERT_FILE`, so existing CA
bundle configuration in your environment is picked up automatically:

```bash
# Works out of the box — no code change needed
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/corp-ca-bundle.crt
```

### Client certificates (mutual TLS)

When your Arize ingress requires clients to present a certificate, set
`client_cert` and `client_key` to the paths of PEM files:

```python
client = ArizeClient(
    api_key=API_KEY,
    single_host="arize.corp.example.com",
    ssl_ca_cert="/etc/ssl/certs/corp-ca-bundle.crt",
    client_cert="/etc/arize/client.crt",
    client_key="/etc/arize/client.key",
)
```

Or set `ARIZE_CLIENT_CERT` and `ARIZE_CLIENT_KEY`. The SDK presents the
certificate on every connection to Arize: REST API, file uploads, record
streaming, Apache Arrow Flight, and OTLP (gRPC) export from experiments.

- Both values must be file paths, not PEM text. The certificate file can hold
  the client certificate followed by its intermediate chain.
- Set both or neither. Setting only one raises `ValueError` when the client is
  created.
- The private key must be unencrypted. Restrict it to its owner
  (`chmod 600`); the SDK logs a warning when group or others can read it.
- Tracing through `arize-otel` does not use these settings. Configure its
  exporters with `OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE` and
  `OTEL_EXPORTER_OTLP_CLIENT_KEY`.

### Egress / CONNECT proxy

For environments where outbound traffic is routed through an HTTP CONNECT proxy,
set `proxy_url`:

```python
client = ArizeClient(
    api_key=API_KEY,
    proxy_url="http://proxy.corp.example.com:8080",
)
```

The `proxy_url` field reads from `ARIZE_PROXY_URL`. It applies to the **REST API**
transport only — Arrow Flight (gRPC) does not support HTTP CONNECT proxies.

For a proxy that requires Basic authentication, include URL-encoded credentials:

```python
from urllib.parse import quote

client = ArizeClient(
    api_key=API_KEY,
    proxy_url=(
        f"http://{quote(PROXY_USERNAME, safe='')}:{quote(PROXY_PASSWORD, safe='')}"
        "@proxy.corp.example.com:8080"
    ),
)
```

Credentials use UTF-8 before Base64 encoding.
Basic authentication uses Base64 encoding, not encryption. Use an `https://` proxy
when the connection to the proxy needs TLS protection. With an `http://` proxy,
the CONNECT request sends the proxy credential without encryption, even when
the destination uses HTTPS.

The REST transport sends these credentials in `Proxy-Authorization` to the proxy,
separate from the Arize API credential. Configure `proxy_url` or `ARIZE_PROXY_URL`
explicitly; the generated urllib3 transport does not automatically read
`HTTPS_PROXY`, `HTTP_PROXY`, or `NO_PROXY`.

> **Note:** `proxy_url` configures an egress CONNECT proxy (traffic passes *through*
> the proxy to reach Arize). This is different from `single_host`/`single_port`,
> which route traffic to a reverse proxy that *terminates* the connection and
> forwards it internally.

### Via Environment Variables

All endpoint and connection settings can be configured via environment variables:

| Variable | Description | Default |
|---|---|---|
| `ARIZE_SINGLE_HOST` | Override all endpoint hosts | — |
| `ARIZE_SINGLE_PORT` | Override all endpoint ports (REST, OTLP, Flight) | `0` (unset) |
| `ARIZE_API_HOST` | REST API host | `api.arize.com` |
| `ARIZE_API_SCHEME` | REST API scheme (`http`/`https`) | `https` |
| `ARIZE_API_PORT` | REST API port (`0` = scheme default) | `0` |
| `ARIZE_OTLP_HOST` | OTLP host | `otlp.arize.com` |
| `ARIZE_OTLP_SCHEME` | OTLP scheme (`http`/`https`) | `https` |
| `ARIZE_OTLP_PORT` | OTLP port (`0` = scheme default) | `0` |
| `ARIZE_FLIGHT_HOST` | Arrow Flight host | `flight.arize.com` |
| `ARIZE_FLIGHT_PORT` | Arrow Flight port | `443` |
| `ARIZE_REQUEST_VERIFY` | SSL certificate verification (`true`/`false`) | `true` |
| `ARIZE_SSL_CA_CERT` | Path to CA bundle file (falls back to `REQUESTS_CA_BUNDLE`, then `SSL_CERT_FILE`) | — |
| `ARIZE_PROXY_URL` | Egress proxy URL (falls back to `HTTPS_PROXY`, then `HTTP_PROXY`) | — |
| `ARIZE_CLIENT_CERT` | Path to the PEM client certificate (and chain) for mutual TLS | — |
| `ARIZE_CLIENT_KEY` | Path to the unencrypted PEM private key for `ARIZE_CLIENT_CERT` | — |

```python
import os

os.environ["ARIZE_SINGLE_HOST"] = "my-proxy.internal"
os.environ["ARIZE_SINGLE_PORT"] = "4040"
os.environ["ARIZE_API_SCHEME"] = "http"
os.environ["ARIZE_OTLP_SCHEME"] = "http"
os.environ["ARIZE_REQUEST_VERIFY"] = "false"
```

# Community

Join our community to connect with thousands of AI builders.

- 🌍 Join our [Slack community](https://arize-ai.slack.com/join/shared_invite/zt-11t1vbu4x-xkBIHmOREQnYnYDH1GDfCg?__hstc=259489365.a667dfafcfa0169c8aee4178d115dc81.1733501603539.1733501603539.1733501603539.1&__hssc=259489365.1.1733501603539&__hsfp=3822854628&submissionGuid=381a0676-8f38-437b-96f2-fc10875658df#/shared-invite/email).
- 📚 Read our [documentation](https://arize.com/docs/ax).
- 💡 Ask questions and provide feedback in the _#arize-support_ channel.
- 𝕏 Follow us on [𝕏](https://twitter.com/ArizeAI).
- 🧑‍🏫 Deep dive into everything [Agents](http://arize.com/ai-agents/) and [LLM Evaluations](https://arize.com/llm-evaluation) on Arize's Learning Hubs.

Copyright 2025 Arize AI, Inc. All Rights Reserved.

## SAML identity providers

Unmanaged mappings return `project_roles: null` (`projectRoles: null` in TypeScript). Arrays, including empty arrays, enable project-role management for the whole identity provider. With role sync enabled, login replaces all project bindings, including manual grants, using the user's matched mappings. Manual grants are preserved only when all mappings are unmanaged.

> **Warning:** The SAML API is alpha and can change without notice.

List returns summary fields. Use get to read metadata, default roles and role mappings. Non-empty space or project assignments require an organization.

Requires Enterprise account-admin access. All operations use the authenticated account.

```python
from arize import ArizeClient
client = ArizeClient()
page = client.saml_identity_providers.list(limit=100)
idp = client.saml_identity_providers.get(idp_id=page.data[0].id)
client.saml_identity_providers.update(idp_id=idp.id, body={"sync_user_roles": False})
```

Use `create(body=...)` to create a configuration. Supply exactly one metadata source. Default login requires all four default fields. With defaults disabled, supply initial role mappings. Use `delete(idp_id=...)` after disabling enforcement. File-managed configurations are read-only. Users and grants remain after deletion.

### SAML role mappings

Use `list_role_mappings(idp_id=...)`, `add_role_mapping(idp_id=..., body=...)`, `update_role_mapping(idp_id=..., mapping_id=..., body=...)` and `remove_role_mapping(idp_id=..., mapping_id=...)` on `client.saml_identity_providers`. Use IDs returned by list or add. Updates keep the mapping ID. Empty assignment lists clear assignments; omitted fields remain unchanged. Removing the last required login or admin mapping fails.

Mapping priority follows configuration order. For custom space roles and project roles, the first matching rule for each resource wins. Built-in space roles use the most permissive matching built-in role. Adding a mapping places it last; updating it preserves its position. Removing and re-adding it moves it to the end and can change effective roles for users who match multiple rules.

For existing users, changes to stored role assignments apply at their next successful SAML login only when `sync_user_roles` is true. Mapping changes do not revoke current sessions or API keys.
