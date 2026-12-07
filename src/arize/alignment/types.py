"""Public types for the alignment subdomain.

An :class:`AlignmentTask` names a dataset, a judge label column, an annotation
column and an alignment function. An :class:`AlignmentRun` is one score
computed with that task for one evaluator version over one dataset version.

Reading an :class:`AlignmentRun` score:

- ``score`` is the fraction of comparable rows on which the evaluator's label
  and the human annotation agreed, from 0 to 1.
- A null ``score`` means no row had both a judge label and a human annotation,
  so nothing was measured. A null ``score`` is not the same as 0: 0 means rows
  were compared and none agreed. Never treat a null ``score`` as 0.
- Read ``score`` together with ``comparable_row_count``: a high ``score`` over
  a small ``comparable_row_count`` is not meaningful.
- A ``FAILED`` run always has a null ``score``, a null
  ``comparable_row_count`` and a ``failed_reason``. It is still a successfully
  created run, not a request error.
- Runs are immutable; scoring again creates a new run.
- Scores are comparable only within one alignment task; a different column
  pair is a different scale.
- ``predicted_entity`` is required on create and may be null on reads for
  older runs that did not record it.

In Python, null is ``None``.
"""

from arize._generated.api_client.models.alignment_function import (
    AlignmentFunction,
)
from arize._generated.api_client.models.alignment_predicted_entity import (
    AlignmentPredictedEntity,
)
from arize._generated.api_client.models.alignment_predicted_entity_type import (
    AlignmentPredictedEntityType,
)
from arize._generated.api_client.models.alignment_run import AlignmentRun
from arize._generated.api_client.models.alignment_task import AlignmentTask
from arize._generated.api_client.models.list_alignment_runs_response import (
    ListAlignmentRunsResponse,
)
from arize._generated.api_client.models.list_alignment_tasks_response import (
    ListAlignmentTasksResponse,
)
from arize._generated.api_client.models.task_run_status import (
    TaskRunStatus as AlignmentRunStatus,
)

__all__ = [
    "AlignmentFunction",
    "AlignmentPredictedEntity",
    "AlignmentPredictedEntityType",
    "AlignmentRun",
    "AlignmentRunStatus",
    "AlignmentTask",
    "ListAlignmentRunsResponse",
    "ListAlignmentTasksResponse",
]
