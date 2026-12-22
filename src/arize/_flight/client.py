from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq
from google.protobuf import json_format
from pyarrow import flight
from tqdm import tqdm

from arize._flight.types import FlightRequestType
from arize._generated.protocol.flight import flight_pb2
from arize.constants.config import FLIGHT_TLS_SCHEME
from arize.constants.pyarrow import (
    DEFAULT_FLIGHT_BATCH_BUDGET_BYTES,
    EXPORT_ROW_GROUP_BUDGET_BYTES,
    FLIGHT_SERVER_MAX_MESSAGE_BYTES,
)
from arize.exceptions.arrow import RecordBatchTooLargeError
from arize.logging import log_a_list
from arize.utils.arrow import split_batches_by_byte_budget
from arize.utils.openinference_conversion import convert_json_str_to_dict
from arize.utils.proto import get_pb_schema_tracing

if TYPE_CHECKING:
    import types
    from collections.abc import Iterable, Iterator

    import pandas as pd

    from arize.config import SDKConfiguration


BytesPair: TypeAlias = tuple[bytes, bytes]
Headers: TypeAlias = list[BytesPair]
FlightPostArrowFileResponse: TypeAlias = (
    flight_pb2.WriteSpanEvaluationResponse
    | flight_pb2.WriteSpanAnnotationResponse
    | flight_pb2.WriteSpanAttributesMetadataResponse
    | flight_pb2.PostExperimentDataResponse
)

logger = logging.getLogger(__name__)


class FlightActionKey(Enum):
    CREATE_EXPERIMENT_DB_ENTRY = "create_experiment_db_entry"
    # GET_DATASET_VERSION = "get_dataset_version"
    # LIST_DATASETS = "list_datasets"
    # DELETE_DATASET = "delete_dataset"
    # DELETE_EXPERIMENT = "delete_experiment"


@dataclass(frozen=True)
class ArizeFlightClient:
    """Low-level Apache Arrow Flight client for Arize data operations.

    This client provides the underlying Flight RPC transport for uploading and
    downloading data to/from Arize using Apache Arrow format. It's used internally
    by public-facing clients (SpansClient, ExperimentsClient, DatasetsClient, etc.)
    and is not intended for direct use by end users.

    The client manages connections, authentication, and protocol buffer serialization
    for Flight operations.
    """

    sdk_config: SDKConfiguration

    # internal cache for the underlying FlightClient
    _client: flight.FlightClient | None = field(
        default=None, init=False, repr=False
    )

    # ---------- Properties ----------

    @property
    def headers(self) -> Headers:
        """Byte-encode the SDK's Flight headers (built-ins + default_headers)."""
        return [
            (key.encode("utf-8"), value.encode("utf-8"))
            for key, value in self.sdk_config.headers_flight.items()
        ]

    @property
    def call_options(self) -> flight.FlightCallOptions:
        return flight.FlightCallOptions(headers=self.headers)

    # ---------- Connection management ----------

    def _ensure_client(self) -> flight.FlightClient:
        """Lazily initialize and return the underlying Flight client connection.

        Returns:
            flight.FlightClient: The initialized Apache Arrow Flight client.
        """
        client = object.__getattribute__(self, "_client")
        if client is not None:
            return client

        # disable TLS verification for local dev on localhost, or if user opts out
        host = self.sdk_config.flight_host
        disable_cert = (
            self.sdk_config.request_verify is False
            or host.lower() == "localhost"
        )

        kwargs: dict[str, object] = {
            "location": f"{self.sdk_config.flight_scheme}://{host}:{self.sdk_config.flight_port}",
            "disable_server_verification": disable_cert,
        }
        if self.sdk_config.ssl_ca_cert and not disable_cert:
            kwargs["tls_root_certs"] = Path(
                self.sdk_config.ssl_ca_cert
            ).read_bytes()
        if self.sdk_config.client_cert_pair:
            if self.sdk_config.flight_scheme == FLIGHT_TLS_SCHEME:
                cert_path, key_path = self.sdk_config.client_cert_pair
                kwargs["cert_chain"] = Path(cert_path).read_bytes()
                kwargs["private_key"] = Path(key_path).read_bytes()
            else:
                logger.warning(
                    "Ignoring the client certificate for Arrow Flight: "
                    "scheme %s does not use TLS.",
                    self.sdk_config.flight_scheme,
                )

        new_client = flight.FlightClient(**kwargs)
        object.__setattr__(self, "_client", new_client)
        return new_client

    def close(self) -> None:
        """Close the Flight client connection and clean up resources."""
        client = object.__getattribute__(self, "_client")
        if client is not None:
            client.close()
            object.__setattr__(self, "_client", None)

    # ---------- Context manager ----------

    def __enter__(self) -> ArizeFlightClient:
        """Context manager entry point. Ensures the Flight client is initialized."""
        self._ensure_client()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        _: types.TracebackType | None,
    ) -> None:
        """Context manager exit point. Closes the Flight client connection."""
        if exc_type:
            logger.error(f"An exception occurred: {exc_val}")
        self.close()

    # ---------- methods simple passthrough wrappers ----------

    def get_flight_info(self, *args: object, **kwargs: object) -> object:
        """Get flight information. Passthrough to underlying Flight client with auth options.

        Returns:
            object: FlightInfo object containing metadata about the requested data stream.
        """
        client = self._ensure_client()
        kwargs.setdefault("options", self.call_options)
        return client.get_flight_info(*args, **kwargs)

    def do_get(
        self, *args: object, **kwargs: object
    ) -> flight.FlightStreamReader:
        """Retrieve data stream via Flight DoGet.

        Passthrough to underlying Flight client with auth options.

        Returns:
            flight.FlightStreamReader: A stream reader for retrieving Arrow record batches.
        """
        client = self._ensure_client()
        kwargs.setdefault("options", self.call_options)
        return client.do_get(*args, **kwargs)

    def do_put(
        self, *args: object, **kwargs: object
    ) -> tuple[flight.FlightStreamWriter, flight.FlightMetadataReader]:
        """Upload data stream via Flight DoPut.

        Passthrough to underlying Flight client with auth options.

        Returns:
            tuple[flight.FlightStreamWriter, flight.FlightMetadataReader]: A tuple containing
                a stream writer for uploading Arrow record batches and a metadata reader for
                receiving server responses.
        """
        client = self._ensure_client()
        kwargs.setdefault("options", self.call_options)
        return client.do_put(*args, **kwargs)

    def do_action(
        self, *args: object, **kwargs: object
    ) -> Iterator[flight.Result]:
        """Execute an action via Flight DoAction.

        Passthrough to underlying Flight client with auth options.

        Returns:
            Iterable[flight.Result]: An iterable of Result objects from the action execution.
        """
        client = self._ensure_client()
        kwargs.setdefault("options", self.call_options)
        return client.do_action(*args, **kwargs)

    # ---------- logging methods ----------

    def log_arrow_table(
        self,
        space_id: str,
        request_type: FlightRequestType,
        reader: pa.RecordBatchReader,
        project_name: str | None = None,
        dataset_id: str | None = None,
        experiment_name: str | None = None,
    ) -> FlightPostArrowFileResponse:
        """Upload Arrow record batches via Flight DoPut.

        Args:
            space_id: Space ID for the request.
            request_type: Type of Flight request (EVALUATION, ANNOTATION, METADATA, or
                LOG_EXPERIMENT_DATA).
            reader: Record batches to upload, written to the stream one at a
                time in iteration order.
            project_name: Project/model name (required for tracing request types).
            dataset_id: Dataset ID (required for experiment request types).
            experiment_name: Experiment name (required for experiment request types).

        Returns:
            FlightPostArrowFileResponse containing the server response, including counts
            of processed records and any errors.

        Raises:
            ValueError: If request_type is unsupported or required parameters are missing
                for the request type.
            RuntimeError: If the Flight request fails.
        """
        pa_schema = reader.schema
        if request_type in (
            FlightRequestType.EVALUATION,
            FlightRequestType.ANNOTATION,
            FlightRequestType.METADATA,
        ):
            if project_name is None:
                raise ValueError(
                    f"project_name is required for {request_type.name} request type"
                )
            proto_schema = get_pb_schema_tracing(project_name=project_name)
            base64_schema = base64.b64encode(proto_schema.SerializeToString())
            pa_schema = append_to_pyarrow_metadata(
                reader.schema, {"arize-schema": base64_schema}
            )

        doput_request = _get_pb_flight_doput_request(
            space_id=space_id,
            request_type=request_type,
            model_id=project_name,
            dataset_id=dataset_id,
            experiment_name=experiment_name,
        )

        descriptor = flight.FlightDescriptor.for_command(
            json_format.MessageToJson(doput_request).encode("utf-8")
        )
        batches = _OversizedBatchWatch(
            split_batches_by_byte_budget(
                reader, max_batch_rows=self.sdk_config.pyarrow_max_chunksize
            )
        )
        try:
            flight_writer, flight_metadata_reader = self.do_put(
                descriptor, pa_schema, options=self.call_options
            )
            with flight_writer:
                for batch in batches:
                    flight_writer.write_batch(batch)
                # indicate that client has flushed all contents to stream
                flight_writer.done_writing()
                # read response from flight server
                flight_response = flight_metadata_reader.read()
                if flight_response is None:
                    return None

        except Exception as e:
            error = batches.explain(e)
            logger.exception("Error logging arrow table to Arize")
            raise RuntimeError(
                f"Error logging arrow table to Arize: {error}"
            ) from error

        match request_type:
            case FlightRequestType.EVALUATION:
                res = flight_pb2.WriteSpanEvaluationResponse()
                res.ParseFromString(flight_response.to_pybytes())
            case FlightRequestType.ANNOTATION:
                res = flight_pb2.WriteSpanAnnotationResponse()
                res.ParseFromString(flight_response.to_pybytes())
            case FlightRequestType.METADATA:
                res = flight_pb2.WriteSpanAttributesMetadataResponse()
                res.ParseFromString(flight_response.to_pybytes())
            case FlightRequestType.LOG_EXPERIMENT_DATA:
                res = flight_pb2.PostExperimentDataResponse()
                res.ParseFromString(flight_response.to_pybytes())
        return res

    # ---------- dataset methods ----------

    def create_dataset(
        self,
        space_id: str,
        dataset_name: str,
        reader: pa.RecordBatchReader,
        *,
        version_name: str = "",
    ) -> str | None:
        """Create a new dataset via Flight DoPut.

        Args:
            space_id: Space ID where the dataset will be created.
            dataset_name: Name for the new dataset.
            reader: Record batches of dataset examples, written to the
                stream one at a time in iteration order.
            version_name: Optional name for the initial dataset version. When
                empty, the server assigns a default timestamp name.

        Returns:
            The created dataset ID as a string.

        Raises:
            RuntimeError: If the Flight request fails.
        """
        doput_request = flight_pb2.DoPutRequest(
            create_dataset=flight_pb2.CreateDatasetRequest(
                space_id=space_id,
                dataset_name=dataset_name,
                dataset_type=flight_pb2.GENERATIVE,
                version_name=version_name,
            )
        )
        descriptor = flight.FlightDescriptor.for_command(
            json_format.MessageToJson(doput_request).encode("utf-8")
        )
        batches = _OversizedBatchWatch(
            split_batches_by_byte_budget(
                reader, max_batch_rows=self.sdk_config.pyarrow_max_chunksize
            )
        )
        try:
            flight_writer, flight_metadata_reader = self.do_put(
                descriptor, reader.schema, options=self.call_options
            )
            with flight_writer:
                for batch in batches:
                    flight_writer.write_batch(batch)
                # indicate that client has flushed all contents to stream
                flight_writer.done_writing()
                # read response from flight server
                flight_response = flight_metadata_reader.read()
                if flight_response is None:
                    return None

                res = flight_pb2.CreateDatasetResponse()
                res.ParseFromString(flight_response.to_pybytes())
                return str(res.dataset_id) if res else None
        except Exception as e:
            error = batches.explain(e)
            logger.exception("Error logging arrow table to Arize")
            raise RuntimeError(
                f"Error logging arrow table to Arize: {error}"
            ) from error

    def get_dataset_examples(
        self,
        space_id: str,
        dataset_id: str,
        dataset_version_id: str | None = None,
    ) -> pd.DataFrame:
        """Retrieve dataset examples via Flight DoGet.

        Args:
            space_id: Space ID containing the dataset.
            dataset_id: Dataset ID to retrieve examples from.
            dataset_version_id: Optional specific version ID. If None, retrieves the
                latest version.

        Returns:
            :class:`pandas.DataFrame`: A pandas DataFrame containing the dataset examples
                with JSON string columns converted to dict objects.

        Raises:
            RuntimeError: If the Flight request fails.
        """
        try:
            reader = self._dataset_examples_reader(
                space_id, dataset_id, dataset_version_id
            )
            # read all data into pandas dataframe
            df = reader.read_all().to_pandas()
            return convert_json_str_to_dict(df)
        except Exception as e:
            logger.exception(f"Failed to get dataset id={dataset_id}")
            raise RuntimeError(f"Failed to get dataset id={dataset_id}") from e

    def export_dataset_examples_to_parquet(
        self,
        space_id: str,
        dataset_id: str,
        dataset_version_id: str | None,
        path: str,
    ) -> None:
        """Stream dataset examples via Flight DoGet into a Parquet file.

        Args:
            space_id: Space ID containing the dataset.
            dataset_id: Dataset ID to retrieve examples from.
            dataset_version_id: Optional specific version ID. If None, retrieves the
                latest version.
            path: Destination Parquet file path.

        Raises:
            RuntimeError: If the Flight request or the write fails.
        """
        try:
            reader = self._dataset_examples_reader(
                space_id, dataset_id, dataset_version_id
            )
            _write_stream_to_parquet(reader, path)
        except Exception as e:
            logger.exception(f"Failed to export dataset id={dataset_id}")
            raise RuntimeError(
                f"Failed to export dataset id={dataset_id}: {e!s}"
            ) from e

    def _dataset_examples_reader(
        self,
        space_id: str,
        dataset_id: str,
        dataset_version_id: str | None,
    ) -> flight.FlightStreamReader:
        # TODO(Kiko): Space ID should not be needed,
        # should work on server tech debt to remove this
        doget_request = flight_pb2.DoGetRequest(
            get_dataset=flight_pb2.GetDatasetRequest(
                space_id=space_id,
                dataset_id=dataset_id,
                dataset_version=dataset_version_id,
            )
        )
        descriptor = flight.Ticket(
            json_format.MessageToJson(doget_request).encode("utf-8")
        )
        return self.do_get(descriptor, options=self.call_options)

    # ---------- experiment methods ----------

    def get_experiment_runs(
        self,
        space_id: str,
        experiment_id: str,
    ) -> pd.DataFrame:
        """Retrieve experiment runs via Flight DoGet.

        Args:
            space_id: Space ID containing the experiment.
            experiment_id: Experiment ID to retrieve runs from.

        Returns:
            :class:`pandas.DataFrame`: A pandas DataFrame containing the experiment runs
                with metadata JSON strings converted to dictionaries and task outputs
                preserved as strings.

        Raises:
            RuntimeError: If the Flight request fails.
        """
        try:
            reader = self._experiment_runs_reader(space_id, experiment_id)
            # read all data into pandas dataframe
            df = reader.read_all().to_pandas()
            return convert_json_str_to_dict(
                df, excluded_columns=("result", "output")
            )
        except Exception as e:
            logger.exception(f"Failed to get experiment id={experiment_id}")
            raise RuntimeError(
                f"Failed to get experiment id={experiment_id}"
            ) from e

    def export_experiment_runs_to_parquet(
        self,
        space_id: str,
        experiment_id: str,
        path: str,
    ) -> None:
        """Stream experiment runs via Flight DoGet into a Parquet file.

        Args:
            space_id: Space ID containing the experiment.
            experiment_id: Experiment ID to retrieve runs from.
            path: Destination Parquet file path.

        Raises:
            RuntimeError: If the Flight request or the write fails.
        """
        try:
            reader = self._experiment_runs_reader(space_id, experiment_id)
            _write_stream_to_parquet(reader, path)
        except Exception as e:
            logger.exception(f"Failed to export experiment id={experiment_id}")
            raise RuntimeError(
                f"Failed to export experiment id={experiment_id}: {e!s}"
            ) from e

    def _experiment_runs_reader(
        self,
        space_id: str,
        experiment_id: str,
    ) -> flight.FlightStreamReader:
        # TODO(Kiko): Space ID should not be needed,
        # should work on server tech debt to remove this
        doget_request = flight_pb2.DoGetRequest(
            get_experiment=flight_pb2.GetExperimentRequest(
                space_id=space_id,
                experiment_id=experiment_id,
            )
        )
        descriptor = flight.Ticket(
            json_format.MessageToJson(doget_request).encode("utf-8")
        )
        return self.do_get(descriptor, options=self.call_options)

    def init_experiment(
        self,
        space_id: str,
        dataset_id: str,
        experiment_name: str,
        *,
        dataset_version_id: str = "",
    ) -> tuple[str, str] | None:
        """Initialize a new experiment via Flight DoAction.

        Creates database entries for a new experiment and allocates a trace model for
        capturing experiment traces.

        Args:
            space_id: Space ID where the experiment will be created.
            dataset_id: Dataset ID the experiment will run against.
            experiment_name: Name for the new experiment.
            dataset_version_id: Dataset version ID to pin. Defaults to the latest version.

        Returns:
            A tuple of (experiment_id, trace_model_name) if successful, None if the
            action response is empty.

        Raises:
            RuntimeError: If the Flight action fails.
        """
        request = flight_pb2.DoActionRequest(
            create_experiment_db_entry=flight_pb2.CreateExperimentDBEntryRequest(
                space_id=space_id,
                dataset_id=dataset_id,
                experiment_name=experiment_name,
                dataset_version_id=dataset_version_id,
            )
        )
        action = flight.Action(
            FlightActionKey.CREATE_EXPERIMENT_DB_ENTRY.value,
            json_format.MessageToJson(request).encode("utf-8"),
        )
        try:
            response = self.do_action(action, options=self.call_options)
        except Exception as e:
            logger.exception(f"Failed to init experiment {experiment_name}")
            raise RuntimeError(
                f"Failed to init experiment {experiment_name}"
            ) from e

        res = next(response, None)
        if res is None:
            return None
        resp_pb = flight_pb2.CreateExperimentDBEntryResponse()
        resp_pb.ParseFromString(res.body.to_pybytes())
        return (
            resp_pb.experiment_id,
            resp_pb.trace_model_name,
        )


class _OversizedBatchWatch:
    """Record batches passed through unchanged, noting the first one the server cannot accept.

    The server fails a stream when one message is over its limit, and that
    failure can reach the client on a later write or on the response read, so
    the batch is noted as it is handed out rather than when the error arrives.
    """

    def __init__(self, batches: Iterable[pa.RecordBatch]) -> None:
        self._batches = batches
        self._oversized: tuple[int, int] | None = None

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        for batch in self._batches:
            if (
                self._oversized is None
                and batch.nbytes > FLIGHT_SERVER_MAX_MESSAGE_BYTES
            ):
                self._oversized = (batch.num_rows, batch.nbytes)
            yield batch

    def explain(self, error: Exception) -> Exception:
        """Return a RecordBatchTooLargeError caused by `error` if an oversized batch was sent."""
        if self._oversized is None:
            return error
        num_rows, nbytes = self._oversized
        too_large = RecordBatchTooLargeError(
            num_rows=num_rows,
            nbytes=nbytes,
            limit_bytes=FLIGHT_SERVER_MAX_MESSAGE_BYTES,
            budget_bytes=DEFAULT_FLIGHT_BATCH_BUDGET_BYTES,
        )
        too_large.__cause__ = error
        return too_large


def _write_stream_to_parquet(
    reader: flight.FlightStreamReader, path: str
) -> None:
    progress_bar = tqdm(
        total=None,
        desc="  exporting rows",
        ncols=80,
        colour="#008000",
        unit=" row",
    )
    partial_path = f"{path}.partial"
    try:
        with pq.ParquetWriter(partial_path, schema=reader.schema) as writer:
            pending: list[pa.RecordBatch] = []
            pending_bytes = 0
            try:
                while True:
                    record_batch = reader.read_chunk().data
                    pending.append(record_batch)
                    pending_bytes += record_batch.nbytes
                    if pending_bytes >= EXPORT_ROW_GROUP_BUDGET_BYTES:
                        writer.write_table(
                            pa.Table.from_batches(pending, reader.schema)
                        )
                        pending, pending_bytes = [], 0
                    progress_bar.update(record_batch.num_rows)
            except StopIteration:
                pass
            if pending:
                writer.write_table(
                    pa.Table.from_batches(pending, reader.schema)
                )
        os.replace(partial_path, path)
    except BaseException:
        # ParquetWriter writes a valid footer on close even after a failed
        # stream, so a partial file would read as a complete export.
        if os.path.exists(partial_path):
            os.remove(partial_path)
        raise
    finally:
        progress_bar.close()


def append_to_pyarrow_metadata(
    pa_schema: pa.Schema, new_metadata: dict[str, object]
) -> object:
    """Append metadata to a PyArrow schema without overwriting existing metadata.

    Args:
        pa_schema: The PyArrow schema to add metadata to.
        new_metadata: Dictionary of metadata key-value pairs to append.

    Returns:
        A new PyArrow schema with the combined metadata.

    Raises:
        KeyError: If any keys in new_metadata already exist in the schema's metadata.
    """
    # Ensure metadata is handled correctly, even if initially None.
    metadata = pa_schema.metadata
    if metadata is None:
        # Initialize an empty dict if schema metadata was None
        metadata = {}

    conflicting_keys = metadata.keys() & new_metadata.keys()
    if conflicting_keys:
        raise KeyError(
            "Cannot append metadata to pyarrow schema. "
            f"There are conflicting keys: {log_a_list(conflicting_keys, join_word='and')}"
        )

    updated_metadata = metadata.copy()
    updated_metadata.update(new_metadata)
    return pa_schema.with_metadata(updated_metadata)


def _get_pb_flight_doput_request(
    space_id: str,
    request_type: FlightRequestType,
    model_id: str | None = None,
    dataset_id: str | None = None,
    experiment_name: str | None = None,
) -> flight_pb2.DoPutRequest:
    """Construct a Flight DoPut protocol buffer request for the given request type.

    Args:
        space_id: Space ID for the request.
        request_type: FlightRequestType enum value.
        model_id: Optional model/project ID (required for tracing request types).
        dataset_id: Optional dataset ID (required for experiment request types).
        experiment_name: Optional experiment name (required for experiment request types).

    Returns:
        A DoPutRequest protocol buffer configured for the specified request type.

    Raises:
        ValueError: If the request_type is unsupported or required parameters are
            missing for the given request_type.
    """
    common_args = {"space_id": space_id}

    if model_id:
        common_args["external_model_id"] = model_id
    if dataset_id:
        common_args["dataset_id"] = dataset_id
    if experiment_name:
        common_args["experiment_name"] = experiment_name

    if model_id:
        # model-based request types
        match request_type:
            case FlightRequestType.EVALUATION:
                return flight_pb2.DoPutRequest(
                    write_span_evaluation_request=flight_pb2.WriteSpanEvaluationRequest(
                        **common_args
                    )
                )
            case FlightRequestType.ANNOTATION:
                return flight_pb2.DoPutRequest(
                    write_span_annotation_request=flight_pb2.WriteSpanAnnotationRequest(
                        **common_args
                    )
                )
            case FlightRequestType.METADATA:
                return flight_pb2.DoPutRequest(
                    write_span_attributes_metadata_request=flight_pb2.WriteSpanAttributesMetadataRequest(
                        **common_args
                    )
                )
            case _:
                raise ValueError(f"Unsupported request_type: {request_type}")

    if dataset_id and experiment_name:
        # dataset-based request types
        match request_type:
            case FlightRequestType.LOG_EXPERIMENT_DATA:
                return flight_pb2.DoPutRequest(
                    post_experiment_data=flight_pb2.PostExperimentDataRequest(
                        **common_args
                    )
                )
            case _:
                raise ValueError(f"Unsupported request_type: {request_type}")

    raise ValueError(
        f"Unsupported combination: {request_type=} with provided arguments."
    )
