"""Evaluator integration operations through the generated HTTP client."""

import json
from traceback import format_exception
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
from urllib3 import HTTPResponse, PoolManager

from arize._generated.api_client.exceptions import ApiException
from arize.client import ArizeClient
from arize.integrations.types import (
    EvaluatorIntegration,
    EvaluatorIntegrationConfig,
    IntegrationType,
    IntegrationValidationError,
)

pytestmark = pytest.mark.unit

ID = "SW50ZWdyYXRpb246MTIz"
ENDPOINT = "https://example.com/eval"
SCHEMA = {"type": "object", "properties": {"output": {"type": "string"}}}
INTEGRATION = {
    "id": ID,
    "type": "EVALUATOR",
    "name": "quality",
    "config": {
        "endpoint": ENDPOINT,
        "input_schema": SCHEMA,
        "has_headers": True,
    },
}


def _response(body: dict, status: int = 200) -> HTTPResponse:
    return HTTPResponse(
        body=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        status=status,
    )


def test_list_and_get_return_evaluator_config(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    page = {"integrations": [INTEGRATION], "pagination": {"has_more": False}}
    replies = [_response(page), _response(page), _response(INTEGRATION)]
    with patch.object(PoolManager, "request", side_effect=replies) as request:
        listed = client.integrations.list(
            integration_type=IntegrationType.EVALUATOR
        )
        fetched = client.integrations.get(
            integration="quality", integration_type=IntegrationType.EVALUATOR
        )
    for item in [*listed.integrations, fetched]:
        assert isinstance(item, EvaluatorIntegration)
        assert isinstance(item.config, EvaluatorIntegrationConfig)
        assert item.config.model_dump() == INTEGRATION["config"]
    list_call, lookup, get_call = request.call_args_list
    for call in (list_call, lookup):
        assert call.args[0] == "GET"
        assert parse_qs(urlsplit(call.args[1]).query)["type"] == ["EVALUATOR"]
    assert parse_qs(urlsplit(lookup.args[1]).query)["name"] == ["quality"]
    assert urlsplit(get_call.args[1]).path == f"/v2/integrations/{ID}"


@pytest.mark.parametrize("headers", [None, {"Authorization": "Bearer test"}])
def test_create_sends_evaluator_config(
    test_api_key: str, headers: dict | None
) -> None:
    client = ArizeClient(api_key=test_api_key)
    with patch.object(
        PoolManager, "request", return_value=_response(INTEGRATION, 201)
    ) as request:
        created = client.integrations.create_evaluator(
            name="quality",
            endpoint=ENDPOINT,
            input_schema=SCHEMA,
            headers=headers,
        )
    method, url = request.call_args.args
    assert (method, urlsplit(url).path) == ("POST", "/v2/integrations")
    body = json.loads(request.call_args.kwargs["body"])
    assert body["type"] == "EVALUATOR"
    assert body["name"] == "quality"
    expected = {"endpoint": ENDPOINT, "input_schema": SCHEMA}
    if headers is not None:
        expected["headers"] = headers
    assert body["config"] == expected
    assert isinstance(created, EvaluatorIntegration)
    assert "headers" not in created.config.model_dump()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"name": "renamed"}, {"name": "renamed"}),
        ({"endpoint": ENDPOINT}, {"config": {"endpoint": ENDPOINT}}),
        ({"input_schema": SCHEMA}, {"config": {"input_schema": SCHEMA}}),
        (
            {"description": None, "scopings": []},
            {"description": None, "scopings": []},
        ),
        ({"headers": None}, {"config": {"headers": None}}),
        ({"headers": {}}, {"config": {"headers": {}}}),
        (
            {"headers": {"X-Eval": "replace"}},
            {"config": {"headers": {"X-Eval": "replace"}}},
        ),
    ],
)
def test_patch_resolves_evaluator_name_and_preserves_payload(
    test_api_key: str, changes: dict, expected: dict
) -> None:
    client = ArizeClient(api_key=test_api_key)
    page = {"integrations": [INTEGRATION], "pagination": {"has_more": False}}
    with patch.object(
        PoolManager,
        "request",
        side_effect=[_response(page), _response(INTEGRATION)],
    ) as request:
        updated = client.integrations.update_evaluator(
            integration="quality", space="qa", **changes
        )
    lookup, update = request.call_args_list
    filters = parse_qs(urlsplit(lookup.args[1]).query)
    assert filters["type"] == ["EVALUATOR"]
    assert filters["name"] == ["quality"]
    assert filters["space_name"] == ["qa"]
    assert update.args[0] == "PATCH"
    assert urlsplit(update.args[1]).path == f"/v2/integrations/{ID}"
    assert json.loads(update.kwargs["body"]) == {
        "type": "EVALUATOR",
        **expected,
    }
    assert isinstance(updated, EvaluatorIntegration)


def test_empty_patch_rejected_before_lookup(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    with (
        patch.object(PoolManager, "request") as request,
        pytest.raises(IntegrationValidationError, match="At least one field"),
    ):
        client.integrations.update_evaluator(integration="quality")
    request.assert_not_called()


@pytest.mark.parametrize(
    "field", ["name", "endpoint", "input_schema", "scopings"]
)
def test_invalid_null_rejects_entire_patch_before_lookup(
    test_api_key: str, field: str
) -> None:
    client = ArizeClient(api_key=test_api_key)
    with (
        patch.object(PoolManager, "request") as request,
        pytest.raises(
            IntegrationValidationError, match=f"^{field} cannot be null"
        ),
    ):
        client.integrations.update_evaluator(
            integration="quality", description="updated", **{field: None}
        )
    request.assert_not_called()


@pytest.mark.parametrize("create", [True, False])
def test_invalid_headers_do_not_leak_values(
    test_api_key: str, create: bool
) -> None:
    client = ArizeClient(api_key=test_api_key)
    headers = {"X-Eval": ["sensitive-value"]}
    with (
        patch.object(PoolManager, "request") as request,
        pytest.raises(IntegrationValidationError, match="headers") as exc,
    ):
        if create:
            client.integrations.create_evaluator(
                name="quality",
                endpoint=ENDPOINT,
                input_schema=SCHEMA,
                headers=headers,
            )
        else:
            client.integrations.update_evaluator(
                integration="quality", headers=headers
            )
    assert "sensitive-value" not in "".join(format_exception(exc.value))
    request.assert_not_called()


def test_create_propagates_feature_gate(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    with (
        patch.object(
            PoolManager,
            "request",
            return_value=_response({"title": "Forbidden"}, 403),
        ),
        pytest.raises(ApiException) as exc,
    ):
        client.integrations.create_evaluator(
            name="quality", endpoint=ENDPOINT, input_schema=SCHEMA
        )
    assert exc.value.status == 403
