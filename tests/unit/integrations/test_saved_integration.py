"""Saved LLM integration tests through the public SDK and generated transport."""

import json
from unittest.mock import patch
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from urllib3 import HTTPResponse, PoolManager

from arize import pre_releases
from arize._generated.api_client.exceptions import ApiException
from arize.client import ArizeClient
from arize.exceptions.spaces import AmbiguousNameError
from arize.integrations.types import (
    IntegrationValidationError,
    TriggerIntegrationTestResponse,
)
from arize.utils.resolve import NotFoundError

pytestmark = pytest.mark.unit

INTEGRATION_ID = "TGxtSW50ZWdyYXRpb246MTI6YUJjRA=="
SPACE_ID = "U3BhY2U6MTIz"
TEST_PATH = f"/v2/integrations/{quote(INTEGRATION_ID, safe='')}/test"


def _response(body: dict, status: int = 200) -> HTTPResponse:
    return HTTPResponse(
        body=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        status=status,
    )


@pytest.mark.parametrize("error_message", [None, "Provider rejected the model"])
def test_by_id_returns_provider_outcome(
    test_api_key: str,
    error_message: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = ArizeClient(api_key=test_api_key)
    success = error_message is None
    response = _response({"success": success, "error_message": error_message})
    pre_releases._WARNED.discard("integrations.test")
    with patch.object(PoolManager, "request", return_value=response) as request:
        result = client.integrations.test(
            integration=INTEGRATION_ID, space=SPACE_ID, model="provider/model"
        )

    request.assert_called_once()
    method, url = request.call_args.args
    assert method == "POST"
    assert urlsplit(url).path == TEST_PATH
    assert json.loads(request.call_args.kwargs["body"]) == {
        "space_id": SPACE_ID,
        "model": "provider/model",
    }
    assert isinstance(result, TriggerIntegrationTestResponse)
    assert result.success is success
    assert result.error_message == error_message
    assert "[BETA] integrations.test" in caplog.text


def test_resolves_llm_name_in_selected_space(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    page = {"has_more": False}
    replies = [
        _response(
            {"spaces": [{"id": SPACE_ID, "name": "QA"}], "pagination": page}
        ),
        _response(
            {
                "integrations": [
                    {"type": "LLM", "name": "Saved", "id": INTEGRATION_ID}
                ],
                "pagination": page,
            }
        ),
        _response({"success": True, "error_message": None}),
    ]
    with patch.object(PoolManager, "request", side_effect=replies) as request:
        client.integrations.test(integration="Saved", space="QA", model="model")

    space, integration, test = request.call_args_list
    assert space.args[0] == "GET"
    assert urlsplit(space.args[1]).path == "/v2/spaces"
    assert parse_qs(urlsplit(space.args[1]).query)["name"] == ["QA"]
    assert integration.args[0] == "GET"
    lookup = urlsplit(integration.args[1])
    assert lookup.path == "/v2/integrations"
    filters = parse_qs(lookup.query)
    assert filters["name"] == ["Saved"]
    assert filters["space_id"] == [SPACE_ID]
    assert filters["type"] == ["LLM"]
    assert urlsplit(test.args[1]).path == TEST_PATH
    assert json.loads(test.kwargs["body"])["space_id"] == SPACE_ID


def test_integration_name_not_found(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    with (
        patch.object(
            PoolManager,
            "request",
            side_effect=lambda *_args, **_kwargs: _response(
                {"integrations": [], "pagination": {"has_more": False}}
            ),
        ) as request,
        pytest.raises(NotFoundError, match="missing"),
    ):
        client.integrations.test(
            integration="missing", space=SPACE_ID, model="model"
        )

    assert request.call_count > 0
    for call in request.call_args_list:
        assert call.args[0] == "GET"
        assert urlsplit(call.args[1]).path == "/v2/integrations"


def test_ambiguous_space_name(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    response = _response(
        {
            "spaces": [
                {"id": SPACE_ID, "name": "QA"},
                {"id": "U3BhY2U6NDU2", "name": "QA"},
            ],
            "pagination": {"has_more": False},
        }
    )
    with (
        patch.object(PoolManager, "request", return_value=response) as request,
        pytest.raises(AmbiguousNameError, match="QA"),
    ):
        client.integrations.test(integration="Saved", space="QA", model="model")

    request.assert_called_once()
    assert urlsplit(request.call_args.args[1]).path == "/v2/spaces"


def test_padded_model_at_max_length(test_api_key: str) -> None:
    client = ArizeClient(api_key=test_api_key)
    model = "m" * 256
    with patch.object(
        PoolManager, "request", return_value=_response({"success": True})
    ) as request:
        client.integrations.test(
            integration=INTEGRATION_ID, space=SPACE_ID, model=f"  {model}\t"
        )

    assert json.loads(request.call_args.kwargs["body"])["model"] == model


@pytest.mark.parametrize("model", ["", " \t\n ", "m" * 257])
def test_invalid_model_skips_name_lookups(
    test_api_key: str, model: str
) -> None:
    client = ArizeClient(api_key=test_api_key)
    with (
        patch.object(PoolManager, "request") as request,
        pytest.raises(IntegrationValidationError, match="model"),
    ):
        client.integrations.test(integration="Saved", space="QA", model=model)

    request.assert_not_called()


@pytest.mark.parametrize("status", [403, 404, 422])
def test_http_errors_raise_api_exception(
    test_api_key: str, status: int
) -> None:
    client = ArizeClient(api_key=test_api_key)
    response = _response({"status": status, "title": "Request failed"}, status)
    with (
        patch.object(PoolManager, "request", return_value=response),
        pytest.raises(ApiException) as exc,
    ):
        client.integrations.test(
            integration=INTEGRATION_ID, space=SPACE_ID, model="model"
        )

    assert exc.value.status == status
