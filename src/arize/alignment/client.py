"""Client implementation for alignment tasks and runs in the Arize platform."""

from __future__ import annotations

from typing import TYPE_CHECKING

from arize.constants.config import DEFAULT_LIST_LIMIT
from arize.pre_releases import ReleaseStage, prerelease_endpoint

if TYPE_CHECKING:
    from arize._generated.api_client.api_client import ApiClient
    from arize.alignment.types import (
        AlignmentFunction,
        AlignmentPredictedEntity,
        AlignmentRun,
        AlignmentTask,
        ListAlignmentRunsResponse,
        ListAlignmentTasksResponse,
    )
    from arize.config import SDKConfiguration


class AlignmentClient:
    """Client for alignment tasks and runs.

    An alignment task compares an evaluator's judge label column with a human
    annotation column on a dataset. An alignment run scores how closely one
    evaluator version's labels matched the human annotations over one dataset
    version, using that task.

    These endpoints are alpha and may change without notice.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.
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

        self._api = gen.AlignmentApi(generated_client)

    @prerelease_endpoint(key="alignment.list_tasks", stage=ReleaseStage.ALPHA)
    def list_tasks(
        self,
        *,
        dataset_id: str,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListAlignmentTasksResponse:
        """List the alignment tasks defined on one dataset.

        Tasks are returned most recently created first. A dataset with no
        alignment tasks returns an empty list.

        Args:
            dataset_id: ID of the dataset whose alignment tasks to list.
            limit: Maximum number of tasks to return. The server enforces an
                upper bound of 100.
            cursor: Opaque pagination cursor returned from a previous response.

        Returns:
            A response object with the alignment tasks and pagination
            information.

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/404/429). A 404 means the dataset does not exist
                or is not visible to the caller.
        """
        return self._api.list_alignment_tasks(
            dataset_id=dataset_id,
            limit=limit,
            cursor=cursor,
        )

    @prerelease_endpoint(key="alignment.create_task", stage=ReleaseStage.ALPHA)
    def create_task(
        self,
        *,
        dataset_id: str,
        name: str,
        judge_label_column: str,
        annotation_column: str,
        alignment_function: AlignmentFunction | None = None,
    ) -> AlignmentTask:
        """Create an alignment task, or return the existing one for the same columns.

        Creating a task is an upsert on the (dataset, judge label column,
        annotation column, alignment function) tuple; the name does not affect
        identity. Passing a new name for an existing tuple returns the existing
        task with its original name rather than renaming it.

        Columns are checked when a run is scored, not when the task is
        created, so a column can be populated after task creation.

        Args:
            dataset_id: ID of the dataset that contains the labels and
                annotations.
            name: Name of the alignment task (1-255 characters). Used only
                when a new task is created.
            judge_label_column: Dataset column holding the evaluator's labels,
                e.g. ``eval.hallucination.label`` for labels already on the
                dataset, or ``output.label`` for labels an experiment produces.
            annotation_column: Dataset column holding the human annotations to
                compare against.
            alignment_function: How labels are compared. When omitted, the
                server uses ``EXACT_MATCH``.

        Returns:
            The created alignment task, or the existing task for the same
            tuple.

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/403/404/422/429).
        """
        from arize._generated import api_client as gen

        body = gen.CreateAlignmentTaskRequest(
            dataset_id=dataset_id,
            name=name,
            judge_label_column=judge_label_column,
            annotation_column=annotation_column,
            alignment_function=alignment_function,
        )
        return self._api.create_alignment_task(
            create_alignment_task_request=body
        )

    @prerelease_endpoint(key="alignment.get_task", stage=ReleaseStage.ALPHA)
    def get_task(self, *, alignment_task_id: str) -> AlignmentTask:
        """Get an alignment task by ID.

        Args:
            alignment_task_id: ID of the alignment task.

        Returns:
            The alignment task, including the column pair and alignment
            function it compares with.

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/404/429).
        """
        return self._api.get_alignment_task(alignment_task_id=alignment_task_id)

    @prerelease_endpoint(key="alignment.create_run", stage=ReleaseStage.ALPHA)
    def create_run(
        self,
        *,
        alignment_task_id: str,
        evaluator_version_id: str,
        dataset_version_id: str,
        predicted_entity: AlignmentPredictedEntity,
    ) -> AlignmentRun:
        """Score one evaluator version against the human annotations.

        Scoring is synchronous: the returned run already carries its ``score``
        and ``comparable_row_count``. See :mod:`arize.alignment.types` for how
        to read them.

        A ``FAILED`` run always has a null ``score``, a null
        ``comparable_row_count`` and a ``failed_reason``. It is still a
        successfully created run, not a request error, so check ``status`` on
        every returned run.

        Args:
            alignment_task_id: ID of the alignment task that defines the column
                pair and alignment function.
            evaluator_version_id: ID of the evaluator version to score. The
                caller needs update access to the evaluator that owns it.
            dataset_version_id: ID of the dataset version to score over. Must
                belong to the alignment task's dataset.
            predicted_entity: The experiment or dataset version that produced
                the judge labels.

        Returns:
            The created alignment run.

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/403/404/422/429). A run that could not be scored
                is returned with ``FAILED`` status and does not raise.
        """
        from arize._generated import api_client as gen

        body = gen.CreateAlignmentRunRequest(
            evaluator_version_id=evaluator_version_id,
            dataset_version_id=dataset_version_id,
            predicted_entity=predicted_entity,
        )
        return self._api.create_alignment_run(
            alignment_task_id=alignment_task_id,
            create_alignment_run_request=body,
        )

    @prerelease_endpoint(key="alignment.list_runs", stage=ReleaseStage.ALPHA)
    def list_runs(
        self,
        *,
        alignment_task_id: str,
        evaluator_id: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListAlignmentRunsResponse:
        """List the alignment runs recorded against one alignment task.

        Runs are returned most recently created first. A task with no runs
        returns an empty list. See :mod:`arize.alignment.types` for how to
        read ``score`` and ``comparable_row_count``.

        Args:
            alignment_task_id: ID of the alignment task whose runs to list.
            evaluator_id: Optional filter to runs that scored a version of this
                evaluator. Keep ``evaluator_id`` identical across a pagination
                sequence: a cursor records only a position, so changing the
                filter mid-sequence silently returns the new filter's results.
            limit: Maximum number of runs to return. The server enforces an
                upper bound of 100.
            cursor: Opaque pagination cursor returned from a previous response.

        Returns:
            A response object with the alignment runs and pagination
            information.

        Raises:
            ApiException: If the REST API returns an error response
                (e.g. 400/401/404/429). A 404 means the task does not exist or
                is not visible to the caller.
        """
        return self._api.list_alignment_runs(
            alignment_task_id=alignment_task_id,
            evaluator_id=evaluator_id,
            limit=limit,
            cursor=cursor,
        )
