"""Client implementation for managing datasets in the Arize platform."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd
import pyarrow as pa

from arize._exporter.validation import validate_input_type
from arize._flight.client import ArizeFlightClient
from arize._generated.api_client import models
from arize.constants.config import (
    DEFAULT_LIST_LIMIT,
    REST_MAX_ITEMS_PER_REQUEST,
)
from arize.datasets.errors import EmptyDatasetError
from arize.datasets.upload import (
    check_unique_ids,
    flight_schema,
    iter_flight_batches,
    prepare_examples_df,
    source_type,
)
from arize.datasets.validation import validate_dataset_df
from arize.exceptions.base import INVALID_ARROW_CONVERSION_MSG
from arize.pre_releases import ReleaseStage, prerelease_endpoint
from arize.utils.cache import cache_resource, load_cached_resource
from arize.utils.file_sources import (
    is_path_input,
    open_source,
    resolve_files,
    unified_source_schema,
)
from arize.utils.records import to_json_records
from arize.utils.resolve import (
    _find_dataset_id,
    _find_space_id,
    _resolve_resource,
)
from arize.utils.response import require_operation_value
from arize.utils.size import to_json_records_within

if TYPE_CHECKING:
    # builtins is needed to use builtins.list in type annotations because
    # the class has a list() method that shadows the built-in list type
    import builtins
    import os
    from collections.abc import Sequence

    from arize._generated.api_client.api_client import ApiClient
    from arize.config import SDKConfiguration
    from arize.datasets.types import (
        Dataset,
        ListDatasetExamplesResponse,
        ListDatasetsResponse,
    )

logger = logging.getLogger(__name__)


def _dataset_examples_from_dataframe(
    dataset_df: pd.DataFrame,
) -> list[models.DatasetExample]:
    """Convert DataFrame rows to dataset examples with JSON-compatible values."""
    return [
        example
        for row in to_json_records(dataset_df)
        if (example := models.DatasetExample.from_dict(row)) is not None
    ]


class DatasetsClient:
    """Client for managing datasets including creation, retrieval, and example management.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.

    The datasets client is a thin wrapper around the generated REST API client,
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

        # Import at runtime so it's still lazy and extras-gated by the parent
        from arize._generated import api_client as gen

        # Use the provided client directly
        self._api = gen.DatasetsApi(generated_client)
        self._spaces_api = gen.SpacesApi(generated_client)

    @prerelease_endpoint(key="datasets.list", stage=ReleaseStage.BETA)
    def list(
        self,
        *,
        name: str | None = None,
        space: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListDatasetsResponse:
        """List datasets the user has access to.

        Datasets are returned in descending creation order (most recently created
        first). Dataset versions are not included in this response; use `get()` to
        retrieve a dataset along with its versions.

        Args:
            name: Optional case-insensitive substring filter on the dataset name.
            space: Optional space filter. If the value is a base64-encoded resource ID it is
                treated as a space ID; otherwise it is used as a case-insensitive
                substring filter on the space name.
            limit: Maximum number of datasets to return. The server enforces an
                upper bound.
            cursor: Opaque pagination cursor returned from a previous response.

        Returns:
            A response object with the datasets and pagination information.

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 401/403/429).
        """
        resolved_space = _resolve_resource(space)
        return self._api.list_datasets(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=name,
            limit=limit,
            cursor=cursor,
        )

    @prerelease_endpoint(key="datasets.create", stage=ReleaseStage.BETA)
    def create(
        self,
        *,
        name: str,
        space: str,
        examples: builtins.list[dict[str, object]]
        | pd.DataFrame
        | str
        | os.PathLike[str]
        | Sequence[str | os.PathLike[str]],
        version_name: str | None = None,
        force_http: bool = False,
    ) -> Dataset:
        """Create a dataset from JSON examples, a DataFrame, or data files.

        Empty datasets are not allowed.

        Payload notes (server-enforced):
            - `name` must be unique within the given space.
            - Each example may contain arbitrary user-defined fields.
            - Do not include system-managed fields on create: `id`, `created_at`,
              `updated_at` (requests containing these fields will be rejected).
            - Each example must contain at least one property (i.e. `{}` is invalid).

        Transport selection:
            - File paths always stream via gRPC + Flight one record batch at a
              time, so the dataset is never fully loaded in memory.
              `force_http=True` raises ValueError for path input.
            - Naming the initial version via `version_name` always uploads via
              gRPC + Flight, so `force_http=True` raises `ValueError`.
            - More than 1000 examples always upload via gRPC + Flight. REST
              accepts at most 1000 examples per request, so `force_http=True`
              raises `ValueError` in that case.
            - Otherwise the examples are converted to JSON records. If that body
              is at or under the configured REST payload threshold (or
              `force_http=True`), this method uploads via REST; if it is larger,
              it uploads via gRPC + Flight.

        Args:
            name: Dataset name (must be unique within the target space).
            space: Space ID or name to create the dataset in.
            examples: Dataset examples either as:
                - a list of JSON-like dicts,
                - a :class:`pandas.DataFrame` (will be converted to records for REST), or
                - a path to a Parquet or Arrow IPC file (`.parquet`, `.arrow`,
                  `.feather`), a directory of such files (searched recursively),
                  or a list of such paths. All files must share a compatible
                  schema; columns missing from some files are filled with nulls.
                NumPy arrays and scalars are converted to plain Python values
                before a REST upload.
            version_name: Optional name for the initial dataset version. When
                omitted, the server assigns a default timestamp name. Not
                compatible with `force_http=True`.
            force_http: If True, force REST upload even if the payload exceeds the
                configured REST payload threshold. Not allowed with file paths,
                `version_name`, or more than 1000 examples.

        Returns:
            The created dataset object as returned by the API.

        Raises:
            TypeError: If `examples` is a list mixing dicts and file paths, or
                is not a list of dicts, a :class:`pandas.DataFrame`, or file paths.
            ValueError: If `examples` is empty, if `version_name` is empty or
                whitespace-only, if `force_http=True` is combined with file
                paths, `version_name`, or more than 1000 examples, if no data
                files are found, if a file has an unsupported suffix, or if the
                files' schemas are incompatible.
            FileNotFoundError: If a given path does not exist.
            BinaryColumnError: If a data file has a bytes column.
            EmptyDatasetError: If the data files hold no rows.
            IDColumnUniqueConstraintError: If the data files repeat an `id`.
            RuntimeError: If the Flight upload path is selected and the Flight request
                fails.
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/409/429).
        """
        if version_name is not None:
            if not version_name.strip():
                raise ValueError("version_name must be a non-empty string")
            if force_http:
                raise ValueError(
                    "force_http=True cannot be used with version_name; "
                    "named initial versions upload via gRPC + Flight"
                )
        if is_path_input(examples):
            if force_http:
                raise ValueError(
                    "force_http=True cannot be used with file paths; "
                    "files are always streamed via gRPC + Flight"
                )
            space_id = _find_space_id(self._spaces_api, space)
            return self._create_dataset_from_files(
                name=name,
                space_id=space_id,
                examples=examples,
                version_name=version_name or "",
            )
        examples = cast(
            "builtins.list[dict[str, object]] | pd.DataFrame", examples
        )
        space_id = _find_space_id(self._spaces_api, space)
        if len(examples) == 0:
            raise ValueError("Cannot create an empty dataset")

        row_count = len(examples)
        if row_count > REST_MAX_ITEMS_PER_REQUEST and force_http:
            raise ValueError(
                f"REST accepts at most {REST_MAX_ITEMS_PER_REQUEST} examples "
                f"per request; got {row_count}. Drop force_http to upload via "
                "Flight, or split the upload."
            )
        if version_name is None and row_count <= REST_MAX_ITEMS_PER_REQUEST:
            data = (
                to_json_records(examples)
                if force_http
                else to_json_records_within(
                    examples, self._sdk_config.max_http_payload_size_mb
                )
            )
            if data is not None:
                from arize._generated import api_client as gen

                body = gen.CreateDatasetRequest(
                    name=name,
                    space_id=space_id,
                    examples=data,
                )
                return self._api.create_dataset(create_dataset_request=body)

        if version_name is None:
            logger.info(
                f"Uploading {len(examples)} examples via REST may be slow. "
                "Trying to convert to DataFrame for more efficient upload via "
                "gRPC + Flight."
            )
        if not isinstance(examples, pd.DataFrame):
            examples = pd.DataFrame(examples)
        return self._create_dataset_from_dataframe(
            name=name,
            space_id=space_id,
            examples=examples,
            version_name=version_name or "",
        )

    @prerelease_endpoint(key="datasets.get", stage=ReleaseStage.BETA)
    def get(
        self,
        *,
        dataset: str,
        space: str | None = None,
    ) -> Dataset:
        """Get a dataset by ID or name.

        The returned dataset includes its dataset versions (sorted by creation time,
        most recent first). Dataset examples are not included; use `list_examples()`
        to retrieve examples.

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.

        Returns:
            The dataset object.

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 401/403/404/429).
        """
        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        return self._api.get_dataset(dataset_id=dataset_id)

    @prerelease_endpoint(key="datasets.delete", stage=ReleaseStage.BETA)
    def delete(
        self,
        *,
        dataset: str,
        space: str | None = None,
    ) -> None:
        """Delete a dataset by ID or name.

        This operation is irreversible.

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.

        Returns:
            This method returns None on success (common empty 204 response).

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 401/403/404/429).
        """
        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        return self._api.delete_dataset(dataset_id=dataset_id)

    @prerelease_endpoint(key="datasets.update", stage=ReleaseStage.BETA)
    def update(
        self,
        *,
        dataset: str,
        space: str | None = None,
        name: str,
    ) -> Dataset:
        """Rename a dataset.

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            name: New name for the dataset. Must be unique within the space.

        Returns:
            The updated dataset object.

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/403/404/409/429).
        """
        from arize._generated import api_client as gen

        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        body = gen.UpdateDatasetRequest(name=name)
        return self._api.update_dataset(
            dataset_id=dataset_id, update_dataset_request=body
        )

    @prerelease_endpoint(key="datasets.list_examples", stage=ReleaseStage.BETA)
    def list_examples(
        self,
        *,
        dataset: str,
        space: str | None = None,
        dataset_version_id: str | None = None,
        filter: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
        all: bool = False,
    ) -> ListDatasetExamplesResponse:
        """List examples for a dataset (optionally for a specific version).

        If `dataset_version_id` is not provided (empty string), the server selects
        the latest dataset version. When `all=False`, this always goes through the
        REST search endpoint, since the filter DSL can't be carried by the plain
        list endpoint.

        Pagination notes:
            - The response includes `pagination` with `has_more` and `next_cursor`.
            - Pass the returned `next_cursor` as `cursor` in the next call to
              retrieve subsequent pages.
            - If `all=True`, this method retrieves all examples via the Flight path,
              and returns them in a single response with `has_more=False`.

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            dataset_version_id: Dataset version ID. If empty, the latest version is
                selected.
            filter: Optional filter expression to narrow results. Not supported
                when `all=True`. An empty or whitespace-only value is omitted
                and no filter is applied. Supports equality, comparison, and
                SQL-style ``AND``/``OR`` operators. Examples::

                    "input = 'What is 2+2?'"
                    "annotation.Correctness.label = 'Correct'"
                    "input = 'What is 2+2?' AND annotation.Correctness.label = 'Correct'"
            limit: Maximum number of examples to return when `all=False`. The server
                enforces an upper bound.
            cursor: Opaque pagination cursor from a previous response's
                ``pagination.next_cursor``. When omitted, results start from the
                first page.
            all: If True, fetch all examples (ignores `filter`, `limit`, and
                `cursor`) via Flight and return a single response.

            Keep `filter` unchanged when paging with `cursor`.

        Returns:
            A response object containing `examples` and `pagination` metadata.

        Raises:
            ValueError: If `filter` is provided together with `all=True`.
            RuntimeError: If the Flight request fails or returns no response when
                `all=True`.
            ApiException: If the REST API returns an error response when
                `all=False`, e.g. 400 for an invalid filter (401/403/404/422/429 also
                possible).
        """
        if filter is not None and not filter.strip():
            filter = None
        if filter and all:
            raise ValueError("filter is not supported when all=True")

        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        if not all:
            from arize._generated import api_client as gen

            body = gen.SearchDatasetExamplesRequest(
                filter=filter,
                limit=limit,
                cursor=cursor,
                dataset_version_id=dataset_version_id,
            )
            return self._api.search_dataset_examples(
                dataset_id=dataset_id,
                search_dataset_examples_request=body,
            )

        dataset_obj = self.get(dataset=dataset_id)
        dataset_updated_at = getattr(dataset_obj, "updated_at", None)
        # TODO(Kiko): Space ID should not be needed,
        # should work on server tech debt to remove this
        space_id = require_operation_value(
            dataset_obj.space_id, field="dataset.space_id"
        )

        cache_id = (
            f"{dataset_id}_{dataset_version_id}"
            if dataset_version_id
            else dataset_id
        )
        dataset_df = None
        # try to load dataset from cache
        if self._sdk_config.enable_caching:
            dataset_df = load_cached_resource(
                cache_dir=self._sdk_config.cache_dir,
                resource="dataset",
                resource_id=cache_id,
                resource_updated_at=dataset_updated_at,
            )
        if dataset_df is not None:
            examples = _dataset_examples_from_dataframe(dataset_df)
            return models.ListDatasetExamplesResponse(
                examples=examples,
                pagination=models.PaginationMetadata(
                    has_more=False,  # Note that all=True
                ),
            )

        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            try:
                dataset_df = flight_client.get_dataset_examples(
                    space_id=space_id,
                    dataset_id=dataset_id,
                    dataset_version_id=dataset_version_id,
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

        # cache dataset for future use
        if self._sdk_config.enable_caching:
            cache_resource(
                cache_dir=self._sdk_config.cache_dir,
                resource="dataset",
                resource_id=cache_id,
                resource_updated_at=dataset_updated_at,
                resource_data=dataset_df,
            )

        examples = _dataset_examples_from_dataframe(dataset_df)
        return models.ListDatasetExamplesResponse(
            examples=examples,
            pagination=models.PaginationMetadata(
                has_more=False,  # Note that all=True
            ),
        )

    def export_to_parquet(
        self,
        *,
        dataset: str,
        space: str | None = None,
        dataset_version_id: str | None = None,
        path: str,
    ) -> None:
        """Export all examples of a dataset to a Parquet file.

        Examples are streamed from Arize and written batch by batch, so datasets
        larger than available memory can be exported. The file holds the same
        rows and columns as ``list_examples(all=True)``, except that JSON-valued
        columns are stored as JSON strings (``json.loads`` gives the dict).

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            dataset_version_id: Dataset version ID. If empty, the latest version is
                selected.
            path: The file path where the Parquet file will be written. An existing
                file at this path is overwritten once the export completes. The
                file is written to ``<path>.partial`` and renamed when complete.

        Raises:
            TypeError: If `path` is not a string.
            ValueError: If `path` is a directory or its parent directory
                does not exist.
            RuntimeError: If the Flight request or the file write fails.
                Nothing is written to `path`, and an existing file there is
                left unchanged.
        """
        validate_input_type(path, "path", str)
        if Path(path).is_dir():
            raise ValueError(f"Path {path!r} is a directory")
        if not Path(path).parent.is_dir():
            raise ValueError(
                f"Parent directory of path {path!r} does not exist"
            )

        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        space_id = require_operation_value(
            self.get(dataset=dataset_id).space_id, field="dataset.space_id"
        )

        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            flight_client.export_dataset_examples_to_parquet(
                space_id=space_id,
                dataset_id=dataset_id,
                dataset_version_id=dataset_version_id,
                path=path,
            )

    # TODO(Kiko): Needs flightserver support
    @prerelease_endpoint(
        key="datasets.append_examples", stage=ReleaseStage.BETA
    )
    def append_examples(
        self,
        *,
        dataset: str,
        space: str | None = None,
        dataset_version_id: str = "",
        examples: builtins.list[dict[str, object]] | pd.DataFrame,
    ) -> models.DatasetVersionWithExampleIds:
        """Append new examples to an existing dataset.

        This method adds examples to an existing dataset version. If
        `dataset_version_id` is not provided (empty string), the server appends
        the examples to the latest dataset version.

        The inserted examples are assigned system-generated IDs by the server.
        The response includes those IDs in `example_ids` and the version they
        were written to in `dataset_version_id`.

        Payload requirements (server-enforced):
            - Each example may contain arbitrary user-defined fields.
            - Do not include system-managed fields on input: `id`, `created_at`,
              `updated_at` (requests containing these fields will be rejected).
            - Each example must contain at least one property (i.e. empty
              examples are not invalid).

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            dataset_version_id: Optional dataset version ID to append examples to. If empty,
                the latest dataset version is selected.
            examples: Examples to append, provided as either:
                - a list of JSON-like dicts, or
                - a :class:`pandas.DataFrame` (converted to records before upload).
                NumPy arrays and scalars are converted to plain Python values.

        Returns:
            A :class:`DatasetVersionWithExampleIds` containing the dataset attributes,
            the version the examples were written to (``dataset_version_id``),
            and the IDs of the inserted examples (``example_ids``).

        Raises:
            AssertionError: If `examples` is not a list of dicts or a :class:`pandas.DataFrame`.
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/404/429).
        """
        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        from arize._generated import api_client as gen

        body = gen.InsertDatasetExamplesRequest(
            examples=to_json_records(examples)
        )

        return self._api.insert_dataset_examples(
            dataset_id=dataset_id,
            dataset_version_id=dataset_version_id,
            insert_dataset_examples_request=body,
        )

    @prerelease_endpoint(
        key="datasets.update_examples", stage=ReleaseStage.BETA
    )
    def update_examples(
        self,
        *,
        dataset: str,
        space: str | None = None,
        dataset_version_id: str = "",
        examples: builtins.list[dict[str, object]],
        new_version: str | None = None,
    ) -> models.DatasetVersionWithExampleIds:
        """Update the content of existing dataset examples, matched by ID.

        An example ID that doesn't exist in the targeted version is ignored
        (no error, no insert).

        Payload requirements (server-enforced):
            - Each example must include `id` (the existing example's ID).
            - Do not include other system-managed fields: `created_at`,
              `updated_at` (requests containing these fields will be rejected).
            - Adding columns not already in the dataset schema is allowed;
              removing existing columns is not.
            - 1 to 1000 examples per request.

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            dataset_version_id: Dataset version ID this update applies to. If
                empty, the latest dataset version is selected.
            examples: Examples to update, as a list of JSON-like dicts. Each dict
                must include `id`; all other keys are treated as user-defined
                fields to update or add. Omitted fields are not removed.
            new_version: Optional name for a new dataset version to create with
                this update, leaving `dataset_version_id` unchanged. If omitted
                or empty, the update is applied in place to `dataset_version_id`.

        Returns:
            A :class:`DatasetVersionWithExampleIds` containing the dataset attributes,
            the version the update was written to (``dataset_version_id``), and the
            IDs of the updated examples (``example_ids``).

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/404/429).
        """
        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        from arize._generated import api_client as gen

        body = gen.UpdateDatasetExamplesRequest(
            examples=[
                obj
                for example in to_json_records(examples)
                if (obj := gen.UpdateDatasetExampleInput.from_dict(example))
                is not None
            ],
            new_version=new_version or None,
        )
        return self._api.update_dataset_examples(
            dataset_id=dataset_id,
            update_dataset_examples_request=body,
            dataset_version_id=dataset_version_id,
        )

    @prerelease_endpoint(
        key="datasets.annotate_examples", stage=ReleaseStage.BETA
    )
    def annotate_examples(
        self,
        *,
        dataset: str,
        space: str | None = None,
        annotations: builtins.list[models.AnnotateRecordInput],
    ) -> None:
        """Write human annotations to a batch of examples in a dataset.

        Annotations are upserted by annotation config name for each example.
        Submitting the same annotation config name for the same example
        overwrites the previous value. Retrying on network failure will
        not create duplicates.

        Up to 1000 examples may be annotated per request.

        The write completes synchronously before the function returns. Visibility
        in read queries may lag by a short interval (HTTP 202 Accepted).

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            annotations: A list of :class:`AnnotateRecordInput` items. Each item
                must include a ``record_id`` (the dataset example ID) and ``values``
                (a list of :class:`AnnotationInput` items with ``name``, and
                optionally ``score``, ``label``, or ``text``).

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/403/404/429).
        """
        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        from arize._generated import api_client as gen

        body = gen.AnnotateDatasetExamplesRequest(annotations=annotations)
        return self._api.annotate_dataset_examples(
            dataset_id=dataset_id,
            annotate_dataset_examples_request=body,
        )

    @prerelease_endpoint(
        key="datasets.delete_examples", stage=ReleaseStage.BETA
    )
    def delete_examples(
        self,
        *,
        dataset: str,
        space: str | None = None,
        dataset_version_id: str,
        examples: builtins.list[str],
    ) -> models.DeleteDatasetExamplesResponse:
        """Delete a batch of examples from a dataset version.

        Examples are removed in place from the given ``dataset_version_id``; no
        new version is created. The delete is partial-tolerant and idempotent:
        re-submitting already-deleted IDs is safe.

        Up to 1000 examples may be deleted per request. ``example_ids`` must not
        contain duplicate or empty IDs.

        Args:
            dataset: Dataset ID or name.
            space: Space ID or name. Required when *dataset* is a name.
            dataset_version_id: Dataset version ID to delete the examples from.
            examples: IDs of the examples to delete (1-1000, no duplicates or
                empty values).

        Returns:
            A :class:`DeleteDatasetExamplesResponse` with ``completed`` (whether
            the operation finished and no retry is needed), ``deleted_example_ids``
            (IDs confirmed deleted), and ``not_deleted_example_ids`` (requested
            IDs that were not deleted).

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/403/404/429).
        """
        dataset_id = _find_dataset_id(
            api=self._api,
            spaces_api=self._spaces_api,
            dataset=dataset,
            space=space,
        )
        from arize._generated import api_client as gen

        body = gen.DeleteDatasetExamplesRequest(
            dataset_version_id=dataset_version_id,
            example_ids=examples,
        )
        return self._api.delete_dataset_examples(
            dataset_id=dataset_id,
            delete_dataset_examples_request=body,
        )

    def _create_dataset_from_dataframe(
        self,
        name: str,
        space_id: str,
        examples: pd.DataFrame,
        *,
        version_name: str = "",
    ) -> Dataset:
        """Internal method to create a dataset using Flight protocol for large example sets."""
        data = prepare_examples_df(examples.copy(), int(time.time() * 1000))

        validation_errors = validate_dataset_df(data)
        if validation_errors:
            raise RuntimeError([e.error_message() for e in validation_errors])

        # Convert to Arrow table
        try:
            logger.debug("Converting data to Arrow format")
            pa_table = pa.Table.from_pandas(data, preserve_index=False)
        except pa.ArrowInvalid as e:
            logger.exception(INVALID_ARROW_CONVERSION_MSG)
            raise pa.ArrowInvalid(
                f"Error converting to Arrow format: {e!s}"
            ) from e
        except Exception:
            logger.exception("Unexpected error creating Arrow table")
            raise

        return self._create_dataset_via_flight(
            name=name,
            space_id=space_id,
            version_name=version_name,
            reader=pa_table.to_reader(
                max_chunksize=self._sdk_config.pyarrow_max_chunksize
            ),
        )

    def _create_dataset_from_files(
        self,
        name: str,
        space_id: str,
        examples: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        *,
        version_name: str = "",
    ) -> Dataset:
        """Stream data files through Flight without loading them into memory.

        Every check that can fail runs before the stream opens: a failure
        mid-stream would leave a partially populated dataset behind.
        """
        files = resolve_files(examples)
        sources = [open_source(path) for path in files]
        source_schema = unified_source_schema(sources, source_type)
        schema = flight_schema(source_schema)
        total_rows = sum(source.num_rows for source in sources)
        if total_rows == 0:
            raise EmptyDatasetError()
        batch_rows = self._sdk_config.pyarrow_max_chunksize
        if "id" in source_schema.names:
            check_unique_ids(sources, batch_rows)

        size_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
        logger.info(
            f"Streaming {total_rows} examples from {len(files)} file(s) "
            f"({size_mb:.1f} MB on disk) via gRPC + Flight."
        )
        return self._create_dataset_via_flight(
            name=name,
            space_id=space_id,
            version_name=version_name,
            reader=pa.RecordBatchReader.from_batches(
                schema,
                iter_flight_batches(
                    sources, schema, batch_rows, int(time.time() * 1000)
                ),
            ),
        )

    def _create_dataset_via_flight(
        self,
        name: str,
        space_id: str,
        reader: pa.RecordBatchReader,
        *,
        version_name: str = "",
    ) -> Dataset:
        response = None
        with ArizeFlightClient(sdk_config=self._sdk_config) as flight_client:
            try:
                response = flight_client.create_dataset(
                    space_id=space_id,
                    dataset_name=name,
                    reader=reader,
                    version_name=version_name,
                )
            except Exception as e:
                msg = f"Error during create request: {e!s}"
                logger.exception(msg)
                raise RuntimeError(msg) from e
        if response is None:
            # This should not happen with proper Flight client implementation,
            # but we handle it defensively
            msg = "No response received from flight server during update"
            logger.error(msg)
            raise RuntimeError(msg)
        # The response from flightserver is the dataset ID. To return the dataset
        # object we make a GET query
        return self.get(dataset=response)
