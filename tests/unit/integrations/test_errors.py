"""Tests for arize.integrations.errors."""

from __future__ import annotations

import json

import pytest

from arize._generated.api_client.exceptions import ApiException
from arize.integrations.errors import client_certificate_error_code
from arize.integrations.types import ClientCertificateErrorCode


def _api_exception(status: int, body: str | None) -> ApiException:
    return ApiException(status=status, reason="error", body=body)


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            400,
            json.dumps({"status": 400, "code": "KEY_DOES_NOT_MATCH"}),
            ClientCertificateErrorCode.KEY_DOES_NOT_MATCH,
        ),
        (400, json.dumps({"status": 400, "detail": "bad"}), None),
        (400, json.dumps({"status": 400, "code": "NEW_FUTURE_CODE"}), None),
        (400, "not json", None),
        (400, json.dumps(["not", "an", "object"]), None),
        (400, None, None),
        (422, json.dumps({"status": 422, "code": "EXPIRED"}), None),
    ],
)
def test_client_certificate_error_code(
    status: int, body: str | None, expected: ClientCertificateErrorCode | None
) -> None:
    """client_certificate_error_code() should read only a known 400 code."""
    assert (
        client_certificate_error_code(_api_exception(status, body)) == expected
    )
