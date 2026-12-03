"""Helpers for reading integration API errors."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from arize._generated.api_client.models.client_certificate_error_code import (
    ClientCertificateErrorCode,
)

if TYPE_CHECKING:
    from arize._generated.api_client.exceptions import ApiException


def client_certificate_error_code(
    error: ApiException,
) -> ClientCertificateErrorCode | None:
    """Return why the API rejected uploaded client certificate material.

    Args:
        error: An ``ApiException`` raised by an integration create or update.

    Returns:
        The :class:`~arize.integrations.types.ClientCertificateErrorCode` from
        a ``400`` response body, or ``None`` when the error is not a rejected
        client certificate or carries a code this SDK version does not know.
    """
    if error.status != 400 or not error.body:
        return None
    try:
        code = json.loads(error.body).get("code")
    except (ValueError, AttributeError):
        return None
    try:
        return ClientCertificateErrorCode(code)
    except ValueError:
        return None
