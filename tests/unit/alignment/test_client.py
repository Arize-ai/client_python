"""Unit tests for src/arize/alignment/client.py."""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from arize import pre_releases
from arize._generated.api_client import ApiClient, ApiException, Configuration
from arize._generated.api_client.rest import RESTResponse
from arize.alignment.client import AlignmentClient
from arize.alignment.types import (
    AlignmentFunction,
    AlignmentPredictedEntity,
    AlignmentPredictedEntityType,
    AlignmentRunStatus,
)
from arize.constants.config import DEFAULT_LIST_LIMIT

TASK_ID = "QWxpZ25tZW50VGFzazox"
DATASET_ID = "RGF0YXNldDox"
DATASET_VERSION_ID = "RGF0YXNldFZlcnNpb246MQ=="
EVALUATOR_ID = "RXZhbHVhdG9yOjE="
EVALUATOR_VERSION_ID = "RXZhbHVhdG9yVmVyc2lvbjox"

TASK_JSON: dict[str, Any] = {
    "id": TASK_ID,
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-01T00:00:00Z",
    "name": "Hallucination judge alignment",
    "dataset_id": DATASET_ID,
    "judge_label_column": "eval.hallucination.label",
    "annotation_column": "annotation.hallucination.label",
    "alignment_function": "EXACT_MATCH",
}


def _run_json(**overrides: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "id": "QWxpZ25tZW50UnVuOjE=",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "alignment_task_id": TASK_ID,
        "evaluator_version_id": EVALUATOR_VERSION_ID,
        "dataset_version_id": DATASET_VERSION_ID,
        "predicted_entity": {
            "id": DATASET_VERSION_ID,
            "entity_type": "DATASET_VERSION",
        },
        "status": "COMPLETED",
        "score": 0.75,
        "comparable_row_count": 40,
        "failed_reason": None,
    }
    run.update(overrides)
    return run


def _pagination(next_cursor: str | None = None) -> dict[str, Any]:
    page: dict[str, Any] = {"has_more": next_cursor is not None}
    if next_cursor is not None:
        page["next_cursor"] = next_cursor
    return page


def _create_run(client: AlignmentClient) -> Any:
    return client.create_run(
        alignment_task_id=TASK_ID,
        evaluator_version_id=EVALUATOR_VERSION_ID,
        dataset_version_id=DATASET_VERSION_ID,
        predicted_entity=AlignmentPredictedEntity(
            id=DATASET_VERSION_ID,
            entity_type=AlignmentPredictedEntityType.DATASET_VERSION,
        ),
    )


class _FakeHTTPResponse:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status = status
        self.reason = "OK" if status < 400 else "Error"
        self.data = json.dumps(body).encode()
        self.headers = {"Content-Type": "application/json"}


class _Transport:
    """Records each request and replies with a queued JSON response."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.replies: list[tuple[int, dict[str, Any]]] = []

    def reply(self, status: int, body: dict[str, Any]) -> None:
        self.replies.append((status, body))

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, Any] | None = None,
        body: Any = None,
        post_params: Any = None,
        _request_timeout: Any = None,
    ) -> RESTResponse:
        self.requests.append({"method": method, "url": url, "body": body})
        status, payload = self.replies.pop(0)
        response = RESTResponse(_FakeHTTPResponse(status, payload))
        response.read()
        return response


@pytest.fixture
def transport() -> _Transport:
    """Provide a fake HTTP transport for the generated client."""
    return _Transport()


@pytest.fixture
def alignment_client(
    mock_sdk_config: Mock, transport: _Transport
) -> AlignmentClient:
    """Provide an AlignmentClient backed by a real generated client."""
    api_client = ApiClient(Configuration(host="https://api.example.com"))
    api_client.rest_client.request = transport.request  # type: ignore[method-assign]
    return AlignmentClient(
        sdk_config=mock_sdk_config, generated_client=api_client
    )


@pytest.mark.unit
class TestAlignmentClientInit:
    """Tests for AlignmentClient.__init__()."""

    def test_creates_alignment_api_with_generated_client(
        self, mock_sdk_config: Mock
    ) -> None:
        """Constructor should pass generated_client to AlignmentApi."""
        generated_client = Mock()
        with patch("arize._generated.api_client.AlignmentApi") as api_cls:
            client = AlignmentClient(
                sdk_config=mock_sdk_config, generated_client=generated_client
            )
        api_cls.assert_called_once_with(generated_client)
        assert client._sdk_config is mock_sdk_config


@pytest.mark.unit
class TestAlignmentClientListTasks:
    """Tests for AlignmentClient.list_tasks()."""

    def test_sends_dataset_id_and_default_limit(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """list_tasks should send dataset_id and the SDK default limit."""
        transport.reply(
            200, {"alignment_tasks": [TASK_JSON], "pagination": _pagination()}
        )

        result = alignment_client.list_tasks(dataset_id=DATASET_ID)

        url = transport.requests[0]["url"]
        assert transport.requests[0]["method"] == "GET"
        assert "/v2/alignment-tasks?" in url
        assert f"dataset_id={DATASET_ID}" in url
        assert f"limit={DEFAULT_LIST_LIMIT}" in url
        assert "cursor=" not in url
        assert result.alignment_tasks[0].id == TASK_ID
        assert (
            result.alignment_tasks[0].alignment_function
            == AlignmentFunction.EXACT_MATCH
        )

    def test_forwards_limit_and_cursor(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """list_tasks should forward explicit limit and cursor."""
        transport.reply(
            200,
            {"alignment_tasks": [], "pagination": _pagination("next-page")},
        )

        result = alignment_client.list_tasks(
            dataset_id=DATASET_ID, limit=5, cursor="abc"
        )

        url = transport.requests[0]["url"]
        assert "limit=5" in url
        assert "cursor=abc" in url
        assert result.alignment_tasks == []
        assert result.pagination.next_cursor == "next-page"

    def test_emits_alpha_prerelease_warning(
        self,
        alignment_client: AlignmentClient,
        transport: _Transport,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the ALPHA prerelease warning."""
        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)
        transport.reply(
            200, {"alignment_tasks": [], "pagination": _pagination()}
        )

        alignment_client.list_tasks(dataset_id=DATASET_ID)

        assert any(
            "ALPHA" in r.message and "alignment.list_tasks" in r.message
            for r in caplog.records
        )


@pytest.mark.unit
class TestAlignmentClientCreateTask:
    """Tests for AlignmentClient.create_task()."""

    @pytest.mark.parametrize("status", [200, 201])
    def test_returns_task_for_created_and_existing(
        self,
        alignment_client: AlignmentClient,
        transport: _Transport,
        status: int,
    ) -> None:
        """create_task returns the task whether it was created or reused."""
        transport.reply(status, TASK_JSON)

        task = alignment_client.create_task(
            dataset_id=DATASET_ID,
            name="Hallucination judge alignment",
            judge_label_column="eval.hallucination.label",
            annotation_column="annotation.hallucination.label",
        )

        assert task.id == TASK_ID
        assert task.name == "Hallucination judge alignment"

    def test_omits_alignment_function_when_not_set(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """An omitted alignment_function is left to the server default."""
        transport.reply(201, TASK_JSON)

        alignment_client.create_task(
            dataset_id=DATASET_ID,
            name="n",
            judge_label_column="eval.hallucination.label",
            annotation_column="annotation.hallucination.label",
        )

        request = transport.requests[0]
        assert request["method"] == "POST"
        assert request["url"].endswith("/v2/alignment-tasks")
        assert request["body"] == {
            "dataset_id": DATASET_ID,
            "name": "n",
            "judge_label_column": "eval.hallucination.label",
            "annotation_column": "annotation.hallucination.label",
        }

    def test_sends_alignment_function_when_set(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """An explicit alignment_function is sent on the wire."""
        transport.reply(201, TASK_JSON)

        alignment_client.create_task(
            dataset_id=DATASET_ID,
            name="n",
            judge_label_column="eval.hallucination.label",
            annotation_column="annotation.hallucination.label",
            alignment_function=AlignmentFunction.EXACT_MATCH,
        )

        assert (
            transport.requests[0]["body"]["alignment_function"] == "EXACT_MATCH"
        )

    def test_existing_task_keeps_original_name(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """Reusing a tuple returns the stored name, not the requested one."""
        transport.reply(200, TASK_JSON)

        task = alignment_client.create_task(
            dataset_id=DATASET_ID,
            name="A different name",
            judge_label_column="eval.hallucination.label",
            annotation_column="annotation.hallucination.label",
        )

        assert task.name == "Hallucination judge alignment"


@pytest.mark.unit
class TestAlignmentClientGetTask:
    """Tests for AlignmentClient.get_task()."""

    def test_gets_task_by_id(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """get_task should GET the task path and return the task."""
        transport.reply(200, TASK_JSON)

        task = alignment_client.get_task(alignment_task_id=TASK_ID)

        assert transport.requests[0]["method"] == "GET"
        assert transport.requests[0]["url"].endswith(
            f"/v2/alignment-tasks/{TASK_ID}"
        )
        assert task.judge_label_column == "eval.hallucination.label"
        assert task.annotation_column == "annotation.hallucination.label"


@pytest.mark.unit
class TestAlignmentClientCreateRun:
    """Tests for AlignmentClient.create_run()."""

    def test_sends_body_and_returns_scored_run(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """create_run should POST the body and return the scored run."""
        transport.reply(201, _run_json())

        run = _create_run(alignment_client)

        request = transport.requests[0]
        assert request["method"] == "POST"
        assert request["url"].endswith(f"/v2/alignment-tasks/{TASK_ID}/runs")
        assert request["body"] == {
            "evaluator_version_id": EVALUATOR_VERSION_ID,
            "dataset_version_id": DATASET_VERSION_ID,
            "predicted_entity": {
                "id": DATASET_VERSION_ID,
                "entity_type": "DATASET_VERSION",
            },
        }
        assert run.status == AlignmentRunStatus.COMPLETED
        assert run.score == 0.75
        assert run.comparable_row_count == 40
        assert run.predicted_entity is not None
        assert (
            run.predicted_entity.entity_type
            == AlignmentPredictedEntityType.DATASET_VERSION
        )

    def test_zero_score_stays_zero(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """A measured score of 0 is returned as 0, not None."""
        transport.reply(201, _run_json(score=0, comparable_row_count=12))

        run = _create_run(alignment_client)

        assert run.score is not None
        assert run.score == 0
        assert run.comparable_row_count == 12

    def test_null_score_stays_none(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """A null score with zero comparable rows is None, never 0."""
        transport.reply(201, _run_json(score=None, comparable_row_count=0))

        run = _create_run(alignment_client)

        assert run.status == AlignmentRunStatus.COMPLETED
        assert run.score is None
        assert run.comparable_row_count == 0

    def test_failed_run_is_returned_not_raised(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """A FAILED run is a 201 with null score, null count and a reason."""
        transport.reply(
            201,
            _run_json(
                status="FAILED",
                score=None,
                comparable_row_count=None,
                failed_reason="Column eval.hallucination.label not found",
            ),
        )

        run = _create_run(alignment_client)

        assert run.status == AlignmentRunStatus.FAILED
        assert run.score is None
        assert run.comparable_row_count is None
        assert run.failed_reason == "Column eval.hallucination.label not found"
        assert run.predicted_entity is not None


@pytest.mark.unit
class TestAlignmentClientListRuns:
    """Tests for AlignmentClient.list_runs()."""

    def test_sends_default_limit_without_filter(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """list_runs omits evaluator_id when unset and applies the default limit."""
        transport.reply(
            200, {"alignment_runs": [_run_json()], "pagination": _pagination()}
        )

        result = alignment_client.list_runs(alignment_task_id=TASK_ID)

        url = transport.requests[0]["url"]
        assert f"/v2/alignment-tasks/{TASK_ID}/runs?" in url
        assert f"limit={DEFAULT_LIST_LIMIT}" in url
        assert "evaluator_id=" not in url
        assert result.alignment_runs[0].score == 0.75

    def test_forwards_evaluator_id_limit_and_cursor(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """list_runs forwards evaluator_id, limit and cursor."""
        transport.reply(
            200, {"alignment_runs": [], "pagination": _pagination()}
        )

        alignment_client.list_runs(
            alignment_task_id=TASK_ID,
            evaluator_id=EVALUATOR_ID,
            limit=10,
            cursor="abc",
        )

        url = transport.requests[0]["url"]
        assert parse_qs(urlsplit(url).query)["evaluator_id"] == [EVALUATOR_ID]
        assert "limit=10" in url
        assert "cursor=abc" in url

    def test_preserves_nullable_fields_per_run(
        self, alignment_client: AlignmentClient, transport: _Transport
    ) -> None:
        """Scored, unmeasured, failed and legacy runs keep their own values."""
        transport.reply(
            200,
            {
                "alignment_runs": [
                    _run_json(score=0, comparable_row_count=8),
                    _run_json(score=None, comparable_row_count=0),
                    _run_json(
                        status="FAILED",
                        score=None,
                        comparable_row_count=None,
                        failed_reason="Scoring failed",
                    ),
                    _run_json(predicted_entity=None),
                ],
                "pagination": _pagination(),
            },
        )

        runs = alignment_client.list_runs(
            alignment_task_id=TASK_ID
        ).alignment_runs

        assert runs[0].score == 0
        assert runs[0].score is not None
        assert runs[1].score is None
        assert runs[1].comparable_row_count == 0
        assert runs[2].status == AlignmentRunStatus.FAILED
        assert runs[2].score is None
        assert runs[2].comparable_row_count is None
        assert runs[2].failed_reason == "Scoring failed"
        assert runs[3].predicted_entity is None


_ERROR_CALLS = {
    "list_tasks": lambda c: c.list_tasks(dataset_id=DATASET_ID),
    "create_task": lambda c: c.create_task(
        dataset_id=DATASET_ID,
        name="Hallucination judge alignment",
        judge_label_column="eval.hallucination.label",
        annotation_column="annotation.hallucination.label",
    ),
    "get_task": lambda c: c.get_task(alignment_task_id=TASK_ID),
    "create_run": _create_run,
    "list_runs": lambda c: c.list_runs(alignment_task_id=TASK_ID),
}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("method", "status"),
    [
        ("list_tasks", 404),
        ("create_task", 403),
        ("create_task", 422),
        ("get_task", 404),
        ("create_run", 403),
        ("create_run", 422),
        ("list_runs", 404),
    ],
)
def test_error_response_raises_api_exception(
    alignment_client: AlignmentClient,
    transport: _Transport,
    method: str,
    status: int,
) -> None:
    """An error status should surface as ApiException with that status."""
    transport.reply(status, {"status": status, "title": "Error"})

    with pytest.raises(ApiException) as exc_info:
        _ERROR_CALLS[method](alignment_client)
    assert exc_info.value.status == status
