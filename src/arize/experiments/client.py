"""Client implementation for managing experiments in the Arize platform."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import opentelemetry.sdk.trace as trace_sdk
import pandas as pd
import pyarrow as pa
from openinference.semconv.resource import ResourceAttributes
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)

from arize._exporter.validation import validate_input_type
from arize._flight.client import ArizeFlightClient
from arize._flight.types import FlightRequestType
from arize._generated.api_client import models
from arize._generated.api_client.exceptions import ApiException
from arize.constants.config import (
    DEFAULT_LIST_LIMIT,
    REST_MAX_ITEMS_PER_REQUEST,
)
from arize.exceptions.base import INVALID_ARROW_CONVERSION_MSG
from arize.experiments.functions import (
    ExperimentMetadata,
    run_experiment,
    transform_to_experiment_format,
)
from arize.experiments.tracing import LLMSpanMetricsCollector
from arize.experiments.upload import (
    flight_schema,
    iter_flight_batches,
    source_type,
)
from arize.pre_releases import ReleaseStage, prerelease_endpoint
from arize.utils.cache import cache_resource, load_cached_resource
from arize.utils.file_sources import (
    is_path_input,
    open_source,
    resolve_files,
    unified_source_schema,
)
from arize.utils.openinference_conversion import (
    convert_boolean_columns_to_str,
    convert_default_columns_to_json_str,
)
from arize.utils.records import to_json_records
from arize.utils.resolve import (
    _find_dataset_id,
    _find_experiment_id,
    _find_space_id,
)
from arize.utils.response import require_operation_value
from arize.utils.size import to_json_records_within

if TYPE_CHECKING:
    # builtins is needed to use builtins.list in type annotations because
    # the class has a list() method that shadows the built-in list type
    import builtins
    import os
    from collections.abc import Sequence

    from opentelemetry.trace import Tracer

    from arize._generated.api_client.api_client import ApiClient
    from arize.config import SDKConfiguration
    from arize.experiments.evaluators.base import Evaluators
    from arize.experiments.evaluators.types import EvaluationResultFieldNames
    from arize.experiments.types import (
        AnnotateRecordInput,
        Experiment,
        ExperimentRunInput,
        ExperimentTask,
        ExperimentTaskFieldNames,
        ExperimentWithRunIds,
        ListExperimentRunsResponse,
        ListExperimentsResponse,
    )

logger = logging.getLogger(__name__)


def _experiment_table(experiment_df: pd.DataFrame) -> pa.Table:
    try:
        logger.debug("Converting data to Arrow format")
        return pa.Table.from_pandas(experiment_df, preserve_index=False)
    except pa.ArrowInvalid as e:
        logger.exception(INVALID_ARROW_CONVERSION_MSG)
        raise pa.ArrowInvalid(f"Error converting to Arrow format: {e!s}") from e
    except Exception:
        logger.exception("Unexpected error creating Arrow table")
        raise


class ExperimentsClient:
    """Client for managing experiments including creation, execution, and result tracking.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.

    The experiments client is a thin wrapper around the generated REST API client,
    using the shared generated API client owned by
    :class:`arize.config.SDKConfiguration`.
    """

    def __init__(
        self, *, sdk_config: SDKConfiguration, generated_client: ApiClient
    ) -> None:
        """
        Args:
            sdk_config: Resolved SDK configuration.
            generated_client: Shared generated API client instance.
        """  # noqa: D205, D212
        self._sdk_config = sdk_config
        from arize._generated import api_client as gen

        # Use the provided client directly for both APIs
        self._api = gen.ExperimentsApi(generated_client)
        self._datasets_api = gen.DatasetsApi(generated_client)
        # Used to resolve `space` for experiments not associated with a dataset.
        self._spaces_api = gen.SpacesApi(generated_client)

    def list(
        self,
        *,
        dataset: str | None = None,
        space: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListExperimentsResponse:
        """List experiments the user has access to.

        Narrows the results by whichever scope is given:
            - ``dataset``: only experiments run on that dataset.
            - ``space``: every experiment in that space, both those associated
              with a dataset and those without one.
            - neither: every experiment across all spaces the caller can read.

        Passing both applies the narrower ``dataset`` scope, with ``space``
        used only to resolve a dataset name.

        Args:
            dataset: Optional dataset name or ID to filter experiments.
            space: Optional space name or ID. Filters to that space when
                ``dataset`` is omitted — the only way to list experiments that
                aren't associated with a dataset — and resolves ``dataset``
                when it is a name.
            limit: Maximum number of experiments to return. The server enforces an
                upper bound.
            cursor: Opaque pagination cursor returned from a previous response.

        Returns:
            A response object with the experiments and pagination information.

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 401/403/429).
        """
        # Callers may pass both `dataset` and `space`, but the endpoint rejects
        # `dataset_id` and `space_id` together — so resolve to exactly one.
        # `dataset` is the narrower scope and wins; `space` then only resolves
        # its name.
        dataset_id: str | None = None
        space_id: str | None = None
        if dataset is not None:
            dataset_id = _find_dataset_id(
                api=self._datasets_api,
                spaces_api=self._spaces_api,
                dataset=dataset,
                space=space,
            )
        elif space is not None:
            space_id = _find_space_id(api=self._spaces_api, space=space)
        return self._api.list_experiments(
            dataset_id=dataset_id,
            space_id=space_id,
            limit=limit,
            cursor=cursor,
        )

    def create(
        self,
        *,
        name: str,
        dataset: str | None = None,
        space: str | None = None,
        dataset_version_id: str | None = None,
        experiment_runs: builtins.list[dict[str, object]]
        | pd.DataFrame
        | str
        | os.PathLike[str]
        | Sequence[str | os.PathLike[str]],
        task_fields: ExperimentTaskFieldNames,
        evaluator_columns: dict[str, EvaluationResultFieldNames] | None = None,
        force_http: bool = False,
    ) -> Experiment:
        """Create an experiment from runs given inline or as data files.

        An experiment belongs to a space and may optionally be associated
        with a dataset. Provide exactly one of:
            - `dataset`: associates the experiment with a dataset; runs may
              reference the dataset's examples via `task_fields.example_id`.
            - `space`: creates a experiment directly in that space.

        Experiments are composed of runs. Each run must include:
            - `example_id`: ID of an existing example in the dataset/version.
              Required only when `dataset` is provided.
            - `output`: Model/task output for the matching example

        You may include any additional user-defined fields per run (e.g. `model`,
        `latency_ms`, `temperature`, `prompt`, `tool_calls`, etc.) that can be used
        for analysis or filtering.

        This method transforms the input runs into the server's expected experiment
        format using `task_fields` and optional `evaluator_columns`.

        Transport selection:
            - File paths always stream via gRPC + Flight one record batch at a
              time, so the runs are never fully loaded in memory. They require
              `dataset`, and `force_http=True` raises ValueError.
            - Pinning a specific version via `dataset_version_id` always uploads
              via gRPC + Flight. It requires `dataset`, and `force_http=True`
              raises `ValueError`.
            - More than 1000 runs always upload via gRPC + Flight. REST accepts
              at most 1000 runs per request, so `force_http=True` raises
              `ValueError` in that case.
            - Otherwise the runs are converted to JSON records. If that body is
              at or under the configured REST payload threshold (or
              `force_http=True`), this method uploads via REST; if it is larger,
              it uploads via gRPC + Flight.
            - Experiments not associated with a dataset always upload via REST,
              since the gRPC + Flight path only supports dataset-associated
              experiments. They therefore accept at most 1000 runs per call.

        Args:
            name: Experiment name. Must be unique within the target dataset
                or space for an experiment not associated with a dataset.
            dataset: Dataset name or ID to attach the experiment to. Provide
                `space` instead for an experiment not associated with a dataset.
            space: For a dataset-associated experiment, an optional space
                name or ID used to resolve `dataset` by name. For an experiment
                not associated with a dataset, the space name or ID to create it in;
                required when `dataset` is not provided.
            dataset_version_id: Optional dataset version ID to pin the
                experiment to. When omitted, the server uses the dataset's
                latest version. Requires `dataset` and cannot be combined with
                `force_http=True`.
            experiment_runs: Experiment runs either as:
                - a list of JSON-like dicts,
                - a :class:`pandas.DataFrame`, or
                - a path to a Parquet or Arrow IPC file (`.parquet`, `.arrow`,
                  `.feather`), a directory of such files (searched recursively),
                  or a list of such paths. All files must share a compatible
                  schema; columns missing from some files are filled with nulls.
                NumPy arrays and scalars are converted to plain Python values
                before a REST upload.
            task_fields: Mapping that identifies the columns/fields containing the
                task results (e.g. `example_id`, output fields).
            evaluator_columns: Optional mapping describing evaluator result columns.
            force_http: If True, force REST upload even if the payload exceeds the
                configured REST payload threshold. Not allowed with file paths,
                `dataset_version_id`, or more than 1000 runs.

        Returns:
            The created experiment object.

        Raises:
            ValueError: If neither `dataset` nor `space` is provided, if
                `dataset_version_id` is empty/whitespace-only, combined with
                `force_http=True`, or provided without `dataset`, if a column
                named by `task_fields` is missing, if more than 1000 runs must go
                over REST (`force_http=True`, or an experiment not associated with
                a dataset), or, for file paths, if `dataset` is not provided,
                `force_http=True`, no data files are found, the files hold no
                rows, or their schemas are incompatible.
            TypeError: If `experiment_runs` is not a list of dicts, a DataFrame,
                or file paths, or is a list mixing dicts and paths.
            FileNotFoundError: If a given path does not exist.
            RuntimeError: If the Flight upload path is selected and the Flight request
                fails.
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/409/429).
        """
        if dataset_version_id is not None:
            if not dataset_version_id.strip():
                raise ValueError(
                    "dataset_version_id must be a non-empty string"
                )
            if dataset is None:
                raise ValueError(
                    "dataset_version_id requires `dataset`; standalone "
                    "experiments are not associated with a dataset"
                )
            if force_http:
                raise ValueError(
                    "force_http=True cannot be used with dataset_version_id; "
                    "pinning a dataset version uploads via gRPC + Flight"
                )
        if is_path_input(experiment_runs):
            if force_http:
                raise ValueError(
                    "force_http=True cannot be used with file paths; "
                    "files are always streamed via gRPC + Flight"
                )
            if dataset is None:
                raise ValueError(
                    "file paths require `dataset`; experiments without a "
                    "dataset upload via REST only"
                )
            return self._create_from_files(
                name=name,
                dataset_id=_find_dataset_id(
                    api=self._datasets_api,
                    spaces_api=self._spaces_api,
                    dataset=dataset,
                    space=space,
                ),
                experiment_runs=experiment_runs,
                task_fields=task_fields,
                evaluator_columns=evaluator_columns,
                dataset_version_id=dataset_version_id or "",
            )

        space_id: str | None = None
        if dataset is not None:
            dataset_id: str | None = _find_dataset_id(
                api=self._datasets_api,
                spaces_api=self._spaces_api,
                dataset=dataset,
                space=space,
            )
        elif space is not None:
            dataset_id = None
            space_id = _find_space_id(api=self._spaces_api, space=space)
        else:
            raise ValueError(
                "Either 'dataset' or 'space' must be provided: 'dataset' to "
                "create an experiment associated with a dataset, or 'space' "
                "to create a standalone experiment."
            )
        if not isinstance(experiment_runs, list | pd.DataFrame):
            raise TypeError(
                "Experiment runs must be a list of dicts or a pandas DataFrame"
            )
        # transform experiment data to experiment format
        experiment_df = transform_to_experiment_format(
            experiment_runs, task_fields, evaluator_columns
        )

        row_count = len(experiment_df)
        if dataset_id is None or force_http:
            if row_count > REST_MAX_ITEMS_PER_REQUEST:
                hint = (
                    "Experiments not associated with a dataset upload via "
                    "REST only; split the upload."
                    if dataset_id is None
                    else "Drop force_http to upload via Flight, or split the "
                    "upload."
                )
                raise ValueError(
                    f"REST accepts at most {REST_MAX_ITEMS_PER_REQUEST} "
                    f"experiment runs per request; got {row_count}. {hint}"
                )
            return self._create_experiment_via_rest(
                name=name,
                dataset_id=dataset_id,
                space_id=space_id,
                runs=to_json_records(experiment_df),
            )
        if (
            dataset_version_id is None
            and row_count <= REST_MAX_ITEMS_PER_REQUEST
        ):
            data = to_json_records_within(
                experiment_df, self._sdk_config.max_http_payload_size_mb
            )
            if data is not None:
                return self._create_experiment_via_rest(
                    name=name,
                    dataset_id=dataset_id,
                    space_id=space_id,
                    runs=data,
                )

        if dataset_version_id is None:
            logger.info(
                f"Uploading {len(experiment_df)} experiment runs via REST may be slow. "
                "Trying for more efficient upload via gRPC + Flight."
            )

        space_id = self._dataset_space_id(dataset_id)
        experiment_id, _ = self._init_experiment_via_flight(
            space_id=space_id,
            dataset_id=dataset_id,
            experiment_name=name,
            dataset_version_id=dataset_version_id or "",
        )
        self._check_dataset_version(experiment_id, dataset_version_id or "")
        pa_table = _experiment_table(experiment_df)
        return self._post_experiment_runs_via_flight(
            name=name,
            dataset_id=dataset_id,
            space_id=space_id,
            reader=pa_table.to_reader(
                max_chunksize=self._sdk_config.pyarrow_max_chunksize
            ),
        )

    def _create_from_files(
        self,
        name: str,
        dataset_id: str,
        experiment_runs: str
        | os.PathLike[str]
        | Sequence[str | os.PathLike[str]],
        task_fields: ExperimentTaskFieldNames,
        evaluator_columns: dict[str, EvaluationResultFieldNames] | None,
        *,
        dataset_version_id: str = "",
    ) -> Experiment:
        """Stream run files through Flight without loading them into memory.

        Every check that can fail runs before the experiment is initialized
        and the stream opens.
        """
        files = resolve_files(experiment_runs)
        sources = [open_source(path) for path in files]
        source_schema = unified_source_schema(sources, source_type)
        schema = flight_schema(source_schema, task_fields, evaluator_columns)
        total_rows = sum(source.num_rows for source in sources)
        if total_rows == 0:
            raise ValueError("experiment run files contain no rows")

        size_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
        logger.info(
            f"Streaming {total_rows} experiment runs from {len(files)} "
            f"file(s) ({size_mb:.1f} MB on disk) via gRPC + Flight."
        )
        space_id = self._dataset_space_id(dataset_id)
        experiment_id, _ = self._init_experiment_via_flight(
            space_id=space_id,
            dataset_id=dataset_id,
            experiment_name=name,
            dataset_version_id=dataset_version_id,
        )
        self._check_dataset_version(experiment_id, dataset_version_id)
        return self._post_experiment_runs_via_flight(
            name=name,
            dataset_id=dataset_id,
            space_id=space_id,
            reader=pa.RecordBatchReader.from_batches(
                schema,
                iter_flight_batches(
                    sources,
                    source_schema,
                    schema,
                    self._sdk_config.pyarrow_max_chunksize,
                    task_fields,
                    evaluator_columns,
                ),
            ),
        )

    def get(
        self,
        *,
        experiment: str,
        dataset: str | None = None,
        space: str | None = None,
    ) -> Experiment:
        """Get an experiment by name or ID.

        The response does not include the experiment's runs. Use `list_runs()` to
        retrieve runs for an experiment.

        Args:
            experiment: Experiment name or ID to retrieve.
            dataset: Optional dataset name or ID used to resolve ``experiment`` by name.
            space: Optional space name or ID. Resolves ``dataset`` when that is a
                name, and — when ``dataset`` is not provided — resolves
                ``experiment`` by name directly within the space, which is the
                only option for an experiment with no dataset.

        Returns:
            The experiment object.

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 401/403/404/429).
        """
        experiment_id = _find_experiment_id(
            api=self._api,
            datasets_api=self._datasets_api,
            spaces_api=self._spaces_api,
            experiment=experiment,
            dataset=dataset,
            space=space,
        )
        return self._api.get_experiment(experiment_id=experiment_id)

    def delete(
        self,
        *,
        experiment: str,
        dataset: str | None = None,
        space: str | None = None,
    ) -> None:
        """Delete an experiment by name or ID.

        This operation is irreversible.

        Args:
            experiment: Experiment name or ID to delete.
            dataset: Optional dataset name or ID used to resolve ``experiment`` by name.
            space: Optional space name or ID used to resolve ``dataset`` by name.

        Returns:
            This method returns None on success (common empty 204 response).

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 401/403/404/429).
        """
        experiment_id = _find_experiment_id(
            api=self._api,
            datasets_api=self._datasets_api,
            spaces_api=self._spaces_api,
            experiment=experiment,
            dataset=dataset,
            space=space,
        )

        return self._api.delete_experiment(
            experiment_id=experiment_id,
        )

    @prerelease_endpoint(key="experiments.list_runs", stage=ReleaseStage.BETA)
    def list_runs(
        self,
        *,
        experiment: str,
        dataset: str | None = None,
        space: str | None = None,
        filter: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
        all: bool = False,
    ) -> ListExperimentRunsResponse:
        """List runs for an experiment.

        Runs are returned in stable ``id`` ascending order.

        Pagination notes:
            - Pass ``pagination.next_cursor`` from the previous response back as
              ``cursor`` to retrieve the next page.
            - The cursor is opaque — do not parse or construct it.
            - Keep ``filter`` unchanged across pages when paging with a cursor.
            - If ``all=True``, this method retrieves all runs via the Flight path
              and returns them in a single response with ``has_more=False``.
              ``filter`` is not supported with ``all=True``.

        Args:
            experiment: Experiment name or ID to list runs for.
            dataset: Optional dataset name or ID used to resolve ``experiment``
                by name, for an experiment associated with a dataset.
            space: Optional space name or ID. Used to resolve ``dataset`` by
                name, or — when ``dataset`` is not provided — to resolve a
                experiment not associated with a dataset's ``experiment`` name directly.
            filter: Optional SQL-like filter expression, the same language as
                span search. Supports unprefixed ``id``, ``output``,
                ``example_id``, custom run columns, ``eval.<name>.score``,
                ``eval.<name>.label``, ``eval.<name>.explanation``,
                ``eval.<name>.metadata.*``, and ``annotation.<name>.*`` when
                present. A present empty or whitespace-only filter is rejected
                by the server (400). A malformed or unparseable filter is
                rejected (422). Omit to return all runs. Not supported when
                ``all=True``.
            limit: Maximum number of runs to return when ``all=False``. Defaults
                to 50; valid range is 1-500.
            cursor: Opaque pagination cursor from a previous response's
                `pagination.next_cursor`. When ``None``, results start from the
                first page.
            all: If True, fetch all runs via Flight and return a single
                response. Raises ``ValueError`` if ``filter`` is provided and
                ignores ``limit``.

        Returns:
            A response object containing ``experiment_runs`` and ``pagination`` metadata.

        Raises:
            ValueError: If ``all=True`` and ``filter`` is provided.
            RuntimeError: If the Flight request fails or returns no response when
                ``all=True``.
            ApiException: If the REST API
                returns an error response when ``all=False`` (e.g. 400/401/403/404/422/429).
        """
        experiment_id = _find_experiment_id(
            api=self._api,
            datasets_api=self._datasets_api,
            spaces_api=self._spaces_api,
            experiment=experiment,
            dataset=dataset,
            space=space,
        )
        if all:
            if filter is not None:
                raise ValueError("filter is not supported with all=True")
            return self._list_all_experiment_runs(experiment_id=experiment_id)
        from arize._generated import api_client as gen

        body = gen.SearchExperimentRunsRequest(
            filter=filter,
            limit=limit,
            cursor=cursor,
        )
        return self._api.search_experiment_runs(
            experiment_id=experiment_id,
            search_experiment_runs_request=body,
        )

    def export_to_parquet(
        self,
        *,
        experiment: str,
        dataset: str | None = None,
        space: str | None = None,
        path: str,
    ) -> None:
        """Export all runs of an experiment to a Parquet file.

        Runs are streamed from Arize and written batch by batch, so experiments
        larger than available memory can be exported. The file holds the same
        rows and columns as ``list_runs(all=True)``, except that JSON-valued
        columns are stored as JSON strings (``json.loads`` gives the dict).
        ``output`` and ``result`` are raw strings, as in ``list_runs``.

        Args:
            experiment: Experiment name or ID to export runs for.
            dataset: Optional dataset name or ID used to resolve ``experiment``
                by name, for an experiment associated with a dataset.
            space: Optional space name or ID. Resolves ``dataset`` when that is a
                name, and — when ``dataset`` is not provided — resolves
                ``experiment`` by name directly within the space.
            path: The file path where the Parquet file will be written. An existing
                file at this path is overwritten once the export completes. The
                file is written to ``<path>.partial`` and renamed when complete.

        Raises:
            TypeError: If ``path`` is not a string.
            ValueError: If ``path`` is a directory or its parent directory
                does not exist.
            RuntimeError: If the Flight request or the file write fails.
                Nothing is written to ``path``, and an existing file there is
                left unchanged.
        """
        validate_input_type(path, "path", str)
        if Path(path).is_dir():
            raise ValueError(f"Path {path!r} is a directory")
        if not Path(path).parent.is_dir():
            raise ValueError(
                f"Parent directory of path {path!r} does not exist"
            )

        experiment_id = _find_experiment_id(
            api=self._api,
            datasets_api=self._datasets_api,
            spaces_api=self._spaces_api,
            experiment=experiment,
            dataset=dataset,
            space=space,
        )
        space_id = require_operation_value(
            self.get(experiment=experiment_id).space_id,
            field="experiment.space_id",
        )

        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            flight_client.export_experiment_runs_to_parquet(
                space_id=space_id,
                experiment_id=experiment_id,
                path=path,
            )

    def _list_all_experiment_runs(
        self, *, experiment_id: str
    ) -> ListExperimentRunsResponse:
        """Fetch every run for an experiment via the Flight path.

        Backs ``list_runs(all=True)``: resolves the experiment's space, streams
        all runs in a single response (``has_more=False``), and caches the result
        when caching is enabled.
        """
        experiment_obj = self.get(experiment=experiment_id)
        experiment_updated_at = getattr(experiment_obj, "updated_at", None)
        space_id = require_operation_value(
            experiment_obj.space_id, field="experiment.space_id"
        )

        experiment_df = None
        # try to load dataset from cache
        if self._sdk_config.enable_caching:
            experiment_df = load_cached_resource(
                cache_dir=self._sdk_config.cache_dir,
                resource="experiment_runs",
                resource_id=experiment_id,
                resource_updated_at=experiment_updated_at,
            )
        if experiment_df is not None:
            experiment_runs = [
                obj
                for run in experiment_df.to_dict(orient="records")
                if (
                    obj := models.ExperimentRun.from_dict(
                        cast("dict[str, Any]", run)
                    )
                )
                is not None
            ]
            return models.ListExperimentRunsResponse(
                experiment_runs=experiment_runs,
                pagination=models.PaginationMetadata(
                    has_more=False,  # Note that all=True
                ),
            )

        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            try:
                experiment_df = flight_client.get_experiment_runs(
                    space_id=space_id,
                    experiment_id=experiment_id,
                )
            except Exception as e:
                msg = f"Error during request: {e!s}"
                logger.exception(msg)
                raise RuntimeError(msg) from e
        if experiment_df is None:
            # This should not happen with proper Flight client implementation,
            # but we handle it defensively
            msg = "No response received from flight server during request"
            logger.error(msg)
            raise RuntimeError(msg)

        # cache experiment for future use
        if self._sdk_config.enable_caching:
            cache_resource(
                cache_dir=self._sdk_config.cache_dir,
                resource="experiment_runs",
                resource_id=experiment_id,
                resource_updated_at=experiment_updated_at,
                resource_data=experiment_df,
            )

        experiment_runs = [
            obj
            for run in experiment_df.to_dict(orient="records")
            if (
                obj := models.ExperimentRun.from_dict(
                    cast("dict[str, Any]", run)
                )
            )
            is not None
        ]
        return models.ListExperimentRunsResponse(
            experiment_runs=experiment_runs,
            pagination=models.PaginationMetadata(
                has_more=False,  # Note that all=True
            ),
        )

    def append_runs(
        self,
        *,
        experiment: str,
        dataset: str | None = None,
        space: str | None = None,
        experiment_runs: builtins.list[ExperimentRunInput] | pd.DataFrame,
    ) -> ExperimentWithRunIds:
        """Append new runs to an existing experiment.

        Runs are inserted in input order. The response includes the generated
        run IDs in `run_ids` (in the same order as the input) and the updated
        experiment attributes.

        Payload requirements (server-enforced):
            - Provide between 1 and 1000 runs per request.
            - Each run must include ``output``. ``example_id`` (ID of an example
              from the experiment's dataset) is required only when the target
              experiment is associated with a dataset.
            - Additional user-defined fields (e.g. ``model``, ``latency_ms``)
              are allowed per run.

        Args:
            experiment: Experiment ID or name to append runs to.
            dataset: Optional dataset name or ID used to resolve ``experiment``
                by name.
            space: Optional space name or ID. Resolves ``dataset`` when that is a
                name, and — when ``dataset`` is not provided — resolves
                ``experiment`` by name directly within the space.
            experiment_runs: Runs to append, provided as either:
                - a list of JSON-like dicts, or
                - a :class:`pandas.DataFrame` (converted to records before upload).

        Returns:
            An :class:`ExperimentWithRunIds` containing the updated experiment
            attributes and the IDs of the inserted runs (``run_ids``), in input order.

        Raises:
            AssertionError: If ``experiment_runs`` is not a list of dicts or a
                :class:`pandas.DataFrame`.
            ApiException: If the REST API returns an error response
                (e.g. 400/401/403/404/429).
        """
        experiment_id = _find_experiment_id(
            api=self._api,
            datasets_api=self._datasets_api,
            spaces_api=self._spaces_api,
            experiment=experiment,
            dataset=dataset,
            space=space,
        )
        from arize._generated import api_client as gen

        if isinstance(experiment_runs, pd.DataFrame):
            runs_create = [
                obj
                for run in to_json_records(experiment_runs)
                if (obj := gen.ExperimentRunInput.from_dict(run)) is not None
            ]
        else:
            runs_create = list(experiment_runs)
        body = gen.InsertExperimentRunsRequest(experiment_runs=runs_create)
        return self._api.insert_experiment_runs(
            experiment_id=experiment_id,
            insert_experiment_runs_request=body,
        )

    def annotate_runs(
        self,
        *,
        experiment: str,
        dataset: str | None = None,
        space: str | None = None,
        annotations: builtins.list[AnnotateRecordInput],
    ) -> None:
        """Write human annotations to a batch of runs in an experiment.

        Annotations are upserted by annotation config name for each run.
        Submitting the same annotation config name for the same run
        overwrites the previous value. Retrying on network failure will
        not create duplicates.

        Up to 1000 runs may be annotated per request.

        The write completes synchronously before the function returns. Visibility
        in read queries may lag by a short interval (HTTP 202 Accepted).

        Args:
            experiment: Experiment ID or name.
            dataset: Optional dataset ID or name used to resolve ``experiment``
                by name.
            space: Optional space ID or name used to resolve ``dataset`` by name.
            annotations: A list of :class:`AnnotateRecordInput` items. Each item
                must include a ``record_id`` (the experiment run ID) and ``values``
                (a list of :class:`AnnotationInput` items with ``name``, and
                optionally ``score``, ``label``, or ``text``).

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/404/429).
        """
        experiment_id = _find_experiment_id(
            api=self._api,
            datasets_api=self._datasets_api,
            spaces_api=self._spaces_api,
            experiment=experiment,
            dataset=dataset,
            space=space,
        )
        from arize._generated import api_client as gen

        body = gen.AnnotateExperimentRunsRequest(annotations=annotations)
        return self._api.annotate_experiment_runs(
            experiment_id=experiment_id,
            annotate_experiment_runs_request=body,
        )

    def run(
        self,
        *,
        name: str,
        dataset: str,
        space: str | None = None,
        task: ExperimentTask,
        evaluators: Evaluators | None = None,
        dry_run: bool = False,
        dry_run_count: int = 10,
        concurrency: int = 3,
        set_global_tracer_provider: bool = False,
        exit_on_error: bool = False,
        timeout: int = 120,
        force_http: bool = False,
        metadata: ExperimentMetadata | dict[str, str] | None = None,
    ) -> tuple[Experiment | None, pd.DataFrame]:
        """Run an experiment on a dataset and optionally upload results.

        This method executes a task against dataset examples, optionally evaluates
        outputs, and (when `dry_run=False`) uploads results to Arize.

        High-level flow:
            1) Resolve the dataset and `space_id`.
            2) Download dataset examples (or load from cache if enabled).
            3) Run the task and evaluators with configurable concurrency.
            4) If not a dry run, upload experiment runs and return the created
                experiment plus the results dataframe.

        Notes:
            - If `dry_run=True`, no data is uploaded and the returned experiment is
              `None`.
            - When `enable_caching=True`, dataset examples may be cached and reused.
            - When `force_http=True`, all gRPC/Flight calls are bypassed and pure
              REST is used instead. Given that the Flight protocol allows to handle
              more rows, the number of rows to run an experiment on is limited to
              500 when using `force_http=True`.

        Args:
            name: Experiment name.
            dataset: Dataset name or ID to run the experiment against.
            space: Optional space name or ID used to resolve ``dataset`` by name.
            task: The task to execute for each dataset example.
            evaluators: Optional evaluators used to score outputs.
            dry_run: If True, do not upload results to Arize.
            dry_run_count: Number of dataset rows to use when `dry_run=True`.
            concurrency: Number of concurrent tasks to run.
            set_global_tracer_provider: If True, sets the global OpenTelemetry tracer
                provider for the experiment run.
            exit_on_error: If True, stop on the first error encountered during
                execution.
            timeout: The timeout in seconds for each task execution. Defaults to 120.
            force_http: If True, bypass gRPC/Flight and use REST only. This is not
                recommended for large datasets since it limits the number of rows to 500
                and may be slower than the Flight path.
            metadata: Optional metadata included in every experiment span. Use
                :class:`~arize.experiments.functions.ExperimentMetadata` for IDE
                autocomplete on known fields (``user_id``, ``user_name``,
                ``user_email``, etc.), or pass any ``dict[str, str]`` for custom
                fields. Dataset fields (``dataset_id``, ``dataset_name``,
                ``dataset_version_id``) are always populated automatically.

        Returns:
            If `dry_run=True`, returns `(None, results_df)`.
            If `dry_run=False`, returns `(experiment, results_df)`.

        Raises:
            RuntimeError: If Flight operations (init/download/upload) fail or return
                no response.
            pa.ArrowInvalid: If converting results to Arrow fails.
            Exception: For unexpected errors during Arrow conversion.
        """
        dataset_id = _find_dataset_id(
            api=self._datasets_api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        # TODO(Kiko): Space ID should not be needed,
        # should work on server tech debt to remove this
        dataset_obj = self._datasets_api.get_dataset(dataset_id=dataset_id)
        space_id = require_operation_value(
            dataset_obj.space_id, field="dataset.space_id"
        )
        dataset_updated_at = getattr(dataset_obj, "updated_at", None)

        # --- Phase 1: init experiment ---
        if dry_run:
            experiment_id = "experiment_id_for_dry_run"
            trace_project_name = "traces_for_dry_run"
        elif force_http:
            # We need an experiment ID to enable tracing
            # TODO(Kiko): This is not needed for now since experiment tracing
            # is not enabled yet for the REST path
            # experiment = self._init_experiment_via_http(
            #     dataset_id,
            #     name,
            # )
            # experiment_id = experiment.id
            # trace_project_name_prefix = "experiment_traces_for_dataset_"
            # trace_project_name = f"{trace_project_name_prefix}{dataset_id}"
            experiment_id = "experiment_id_for_http_run"
            trace_project_name = "traces_for_http_run"
        else:
            experiment_id, trace_project_name = (
                self._init_experiment_via_flight(
                    space_id=space_id,
                    dataset_id=dataset_id,
                    experiment_name=name,
                )
            )

        # Resolve dataset_version_id from the initialized experiment.
        # Skipped for dry-runs (synthetic IDs); for force_http the API call
        # will fail gracefully until _init_experiment_via_http is enabled.
        dataset_version_id: str | None = None
        if not dry_run:
            try:
                exp_obj = self._api.get_experiment(experiment_id=experiment_id)
                dataset_version_id = exp_obj.dataset_version_id
            except ApiException:
                logger.debug(
                    "Could not retrieve dataset_version_id for experiment metadata"
                )

        # --- Phase 2: obtain dataset (download or from cache) ---
        # Don't cache force_http fetches — row count is limited to 500
        use_cache = self._sdk_config.enable_caching and not force_http
        dataset_df = (
            load_cached_resource(
                cache_dir=self._sdk_config.cache_dir,
                resource="dataset",
                resource_id=dataset_id,
                resource_updated_at=dataset_updated_at,
            )
            if use_cache
            else None
        )
        if dataset_df is None or dataset_df.empty:
            if force_http:
                dataset_df = self._get_dataset_examples_via_http(
                    dataset_id=dataset_id,
                )
            else:
                dataset_df = self._get_dataset_examples_via_flight(
                    space_id=space_id,
                    dataset_id=dataset_id,
                )

        if dataset_df is None or dataset_df.empty:
            raise ValueError(f"Dataset {dataset_id} is empty")

        if use_cache:
            cache_resource(
                cache_dir=self._sdk_config.cache_dir,
                resource="dataset",
                resource_id=dataset_id,
                resource_updated_at=dataset_updated_at,
                resource_data=dataset_df,
            )

        if dry_run:
            # only dry_run experiment on a subset (first N rows) of the dataset
            dataset_df = dataset_df.head(dry_run_count)

        # --- Phase 3: run experiment locally ---
        tracer, resource, metrics_collector = _get_tracer_resource(
            project_name=trace_project_name,
            space_id=space_id,
            api_key=self._sdk_config.api_key,
            endpoint=self._sdk_config.otlp_url,
            dry_run=dry_run,
            set_global_tracer_provider=set_global_tracer_provider,
            ssl_ca_cert=self._sdk_config.ssl_ca_cert,
            client_cert_pair=self._sdk_config.client_cert_pair,
        )

        internal_metadata: dict[str, str] = {
            "dataset_id": dataset_id,
            **(
                {"dataset_name": dataset_obj.name}
                if dataset_obj.name is not None
                else {}
            ),
            **(
                {"dataset_version_id": dataset_version_id}
                if dataset_version_id
                else {}
            ),
            **(metadata or {}),  # type: ignore[dict-item]
        }
        output_df = run_experiment(
            experiment_name=name,
            experiment_id=experiment_id,
            dataset=dataset_df,
            task=task,
            tracer=tracer,
            resource=resource,
            metrics_collector=metrics_collector,
            evaluators=evaluators,
            concurrency=concurrency,
            exit_on_error=exit_on_error,
            timeout=timeout,
            metadata=internal_metadata,
        )

        output_df = convert_default_columns_to_json_str(output_df)
        output_df = convert_boolean_columns_to_str(output_df)

        if dry_run:
            return None, output_df

        # --- Phase 4: upload results ---
        if force_http:
            return self._post_experiment_runs_via_http(
                name=name,
                dataset_id=dataset_id,
                experiment_df=output_df,
            ), output_df
        pa_table = _experiment_table(output_df)
        return self._post_experiment_runs_via_flight(
            name=name,
            dataset_id=dataset_id,
            space_id=space_id,
            reader=pa_table.to_reader(
                max_chunksize=self._sdk_config.pyarrow_max_chunksize
            ),
        ), output_df

    # def _init_experiment_via_http(
    #     self,
    #     dataset_id: str,
    #     experiment_name: str,
    # ) -> Experiment:
    #     from arize._generated import api_client as gen
    #
    #     body = gen.CreateExperimentRequest(
    #         name=experiment_name,
    #         dataset_id=dataset_id,
    #         experiment_runs=[],
    #     )
    #     try:
    #         response = self._api.create_experiment(
    #             create_experiment_request=body
    #         )
    #     except Exception as e:
    #         msg = f"Error during REST request: {e!s}"
    #         logger.exception(msg)
    #         raise RuntimeError(msg) from e
    #     return response

    def _init_experiment_via_flight(
        self,
        space_id: str,
        dataset_id: str,
        experiment_name: str,
        *,
        dataset_version_id: str = "",
    ) -> tuple[str, str]:
        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            response = None
            try:
                response = flight_client.init_experiment(
                    space_id=space_id,
                    dataset_id=dataset_id,
                    experiment_name=experiment_name,
                    dataset_version_id=dataset_version_id,
                )
            except Exception as e:
                msg = f"Error during request: {e!s}"
                logger.exception(msg)
                raise RuntimeError(msg) from e

            if response is None:
                # This should not happen with proper Flight client implementation,
                # but we handle it defensively
                msg = "No response received from flight server during request"
                logger.error(msg)
                raise RuntimeError(msg)
            experiment_id, trace_project_name = response
            return experiment_id, trace_project_name

    def _check_dataset_version(
        self, experiment_id: str, dataset_version_id: str
    ) -> None:
        if not dataset_version_id:
            return
        actual = self.get(experiment=experiment_id).dataset_version_id
        if actual != dataset_version_id:
            raise RuntimeError(
                f"The Flight server ignored dataset_version_id. The experiment "
                f"should be on version {dataset_version_id} but is on {actual}. "
                f"The server predates this feature and needs upgrading."
            )

    def _get_dataset_examples_via_http(
        self,
        dataset_id: str,
    ) -> pd.DataFrame:
        try:
            response = self._datasets_api.list_dataset_examples(
                dataset_id=dataset_id,
                limit=500,
            )
        except Exception as e:
            msg = f"Error fetching dataset examples via REST: {e!s}"
            logger.exception(msg)
            raise RuntimeError(msg) from e

        return response.to_df()  # type: ignore[attr-defined]

    def _get_dataset_examples_via_flight(
        self,
        space_id: str,
        dataset_id: str,
    ) -> pd.DataFrame:
        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            try:
                dataset_df = flight_client.get_dataset_examples(
                    space_id=space_id,
                    dataset_id=dataset_id,
                )
            except Exception as e:
                msg = f"Error during request: {e!s}"
                logger.exception(msg)
                raise RuntimeError(msg) from e
            if dataset_df is None:
                # This should not happen with proper Flight client implementation,
                # but we handle it defensively
                msg = "No response received from flight server during request"
                logger.error(msg)
                raise RuntimeError(msg)
            return dataset_df

    def _post_experiment_runs_via_http(
        self,
        name: str,
        dataset_id: str,
        experiment_df: pd.DataFrame,
    ) -> Experiment:
        # TODO(Kiko): Once we enable experiment tracing for the REST path,
        # we will need to replace the create call for an append runs call
        return self._create_experiment_via_rest(
            name=name,
            dataset_id=dataset_id,
            space_id=None,
            runs=to_json_records(experiment_df),
        )

    def _create_experiment_via_rest(
        self,
        *,
        name: str,
        dataset_id: str | None,
        space_id: str | None,
        runs: builtins.list[dict[str, Any]],
    ) -> Experiment:
        from arize._generated import api_client as gen

        runs_create = [
            obj
            for run in runs
            if (obj := gen.ExperimentRunInput.from_dict(run)) is not None
        ]
        if dataset_id is not None:
            body = gen.CreateExperimentRequest(
                name=name,
                dataset_id=dataset_id,
                experiment_runs=runs_create,
            )
        else:
            body = gen.CreateExperimentRequest(
                name=name,
                space_id=space_id,
                experiment_runs=runs_create,
            )
        return self._api.create_experiment(create_experiment_request=body)

    def _dataset_space_id(self, dataset_id: str) -> str:
        # TODO(Kiko): Space ID should not be needed,
        # should work on server tech debt to remove this
        dataset_obj = self._datasets_api.get_dataset(dataset_id=dataset_id)
        return require_operation_value(
            dataset_obj.space_id, field="dataset.space_id"
        )

    def _post_experiment_runs_via_flight(
        self,
        name: str,
        dataset_id: str,
        space_id: str,
        reader: pa.RecordBatchReader,
    ) -> Experiment:
        """Stream the runs of an already-initialized experiment over Flight."""
        request_type = FlightRequestType.LOG_EXPERIMENT_DATA
        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            post_resp = None
            try:
                post_resp = flight_client.log_arrow_table(
                    space_id=space_id,
                    reader=reader,
                    dataset_id=dataset_id,
                    experiment_name=name,
                    request_type=request_type,
                )
            except Exception as e:
                msg = f"Error during update request: {e!s}"
                logger.exception(msg)
                raise RuntimeError(msg) from e

            if post_resp is None:
                # This should not happen with proper Flight client implementation,
                # but we handle it defensively
                msg = "No response received from flight server during request"
                logger.error(msg)
                raise RuntimeError(msg)

        return self.get(experiment=str(post_resp.experiment_id))


def _get_tracer_resource(
    project_name: str,
    space_id: str,
    api_key: str,
    endpoint: str,
    dry_run: bool = False,
    set_global_tracer_provider: bool = False,
    ssl_ca_cert: str = "",
    client_cert_pair: tuple[str, str] | None = None,
) -> tuple[Tracer, Resource, LLMSpanMetricsCollector]:
    """Initialize the OpenTelemetry tracer, resource, and LLM metrics collector for experiment tracing."""
    resource = Resource(
        {
            ResourceAttributes.PROJECT_NAME: project_name,
        }
    )
    tracer_provider = trace_sdk.TracerProvider(resource=resource)
    headers = {
        "authorization": api_key,
        "arize-space-id": space_id,
        "arize-interface": "otel",
    }
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter as GrpcSpanExporter,
    )

    use_tls = any(endpoint.startswith(v) for v in ["https://", "grpc+tls://"])
    if client_cert_pair and not use_tls and not dry_run:
        logger.warning(
            "Ignoring the client certificate for experiment tracing: "
            "OTLP endpoint %s does not use TLS.",
            endpoint,
        )
        client_cert_pair = None

    exporter: SpanExporter
    if dry_run:
        exporter = ConsoleSpanExporter()
    elif ssl_ca_cert or client_cert_pair:
        from pathlib import Path

        import grpc

        root_certificates = (
            Path(ssl_ca_cert).read_bytes() if ssl_ca_cert else None
        )
        private_key = certificate_chain = None
        if client_cert_pair:
            certificate_chain = Path(client_cert_pair[0]).read_bytes()
            private_key = Path(client_cert_pair[1]).read_bytes()
        credentials = grpc.ssl_channel_credentials(
            root_certificates=root_certificates,
            private_key=private_key,
            certificate_chain=certificate_chain,
        )
        exporter = GrpcSpanExporter(
            endpoint=endpoint, credentials=credentials, headers=headers
        )
    else:
        exporter = GrpcSpanExporter(
            endpoint=endpoint, insecure=not use_tls, headers=headers
        )
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    metrics_collector = LLMSpanMetricsCollector()
    tracer_provider.add_span_processor(metrics_collector)

    if set_global_tracer_provider:
        trace.set_tracer_provider(tracer_provider)

    return tracer_provider.get_tracer(__name__), resource, metrics_collector
