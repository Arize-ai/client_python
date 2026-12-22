"""Integration tests for SpacesClient end-to-end flows against the real Arize API.

Each test creates real resources, exercises the full lifecycle, and always
cleans up after itself — even on failure.

Run with:
    ARIZE_API_KEY=<key> ARIZE_TEST_ORG_ID=<org-id> \
        pytest tests/integration/test_spaces_flows.py -m integration -v

The account isolation test also uses ARIZE_TEST_OTHER_ACCOUNT_API_KEY and
ARIZE_TEST_USER_ID, the ID of a user in the test organization.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from arize._generated.api_client.exceptions import ApiException
from arize.spaces.types import PredefinedSpaceRole
from arize.utils.resolve import is_resource_id

if TYPE_CHECKING:
    from collections.abc import Callable

API_KEY = os.environ.get("ARIZE_API_KEY", "")
ORG_ID = os.environ.get("ARIZE_TEST_ORG_ID", "")
OTHER_ACCOUNT_API_KEY = os.environ.get("ARIZE_TEST_OTHER_ACCOUNT_API_KEY", "")
USER_ID = os.environ.get("ARIZE_TEST_USER_ID", "")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not API_KEY or not ORG_ID,
        reason="ARIZE_API_KEY and ARIZE_TEST_ORG_ID must be set",
    ),
]


def _unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


@pytest.fixture(scope="module")
def arize_client() -> Any:
    from arize.client import ArizeClient

    return ArizeClient(api_key=API_KEY)


@pytest.fixture(scope="module")
def spaces_client(arize_client: Any) -> Any:
    return arize_client.spaces


@pytest.mark.skipif(
    not OTHER_ACCOUNT_API_KEY or not USER_ID,
    reason="Set ARIZE_TEST_OTHER_ACCOUNT_API_KEY and ARIZE_TEST_USER_ID",
)
def test_space_endpoints_hide_spaces_from_other_accounts(
    spaces_client: Any,
) -> None:
    from arize.client import ArizeClient

    outsider = ArizeClient(api_key=OTHER_ACCOUNT_API_KEY).spaces
    assert outsider.list(limit=1) is not None
    name = _unique("sdk-test-isolated-space")
    space = spaces_client.create(name=name, organization_id=ORG_ID)
    try:
        attempts: list[tuple[str, Callable[[], object]]] = [
            ("get", lambda: outsider.get(space=space.id)),
            (
                "update",
                lambda: outsider.update(space=space.id, name=f"{name}-updated"),
            ),
            ("list users", lambda: outsider.list_users(space=space.id)),
            (
                "add user",
                lambda: outsider.add_user(
                    space=space.id,
                    user_id=USER_ID,
                    role=PredefinedSpaceRole(name="MEMBER"),
                ),
            ),
            (
                "remove user",
                lambda: outsider.remove_user(space=space.id, user_id=USER_ID),
            ),
            ("delete", lambda: outsider.delete(space=space.id)),
        ]
        for operation, attempt in attempts:
            with pytest.raises(ApiException) as error:
                attempt()
            assert error.value.status == 404, operation
            problem = json.loads(error.value.body or "{}")
            assert problem.get("detail") == "Space not found", operation

        assert spaces_client.get(space=space.id).name == name
    finally:
        spaces_client.delete(space=space.id)


class TestSpacesCRUD:
    """End-to-end CRUD flows for SpacesClient."""

    def test_create_get_by_id(self, spaces_client: Any) -> None:
        """Create a space, retrieve it by ID."""
        name = _unique("sdk-test-space")
        space = spaces_client.create(name=name, organization_id=ORG_ID)
        try:
            assert space.name == name
            assert is_resource_id(space.id)

            fetched = spaces_client.get(space=space.id)
            assert fetched.id == space.id
            assert fetched.name == name
        finally:
            spaces_client.delete(space=space.id)

    def test_create_get_by_name(self, spaces_client: Any) -> None:
        """Create a space, retrieve it by name."""
        name = _unique("sdk-test-space")
        space = spaces_client.create(name=name, organization_id=ORG_ID)
        try:
            fetched = spaces_client.get(space=name)
            assert fetched.id == space.id
            assert fetched.name == name
        finally:
            spaces_client.delete(space=space.id)

    def test_create_appears_in_list(self, spaces_client: Any) -> None:
        """Newly created space appears in list() results."""
        name = _unique("sdk-test-space")
        space = spaces_client.create(name=name, organization_id=ORG_ID)
        try:
            resp = spaces_client.list(limit=100)
            space_ids = [s.id for s in resp.spaces]
            assert space.id in space_ids
        finally:
            spaces_client.delete(space=space.id)

    def test_create_update_name(self, spaces_client: Any) -> None:
        """Create a space then update its name."""
        original_name = _unique("sdk-test-space")
        space = spaces_client.create(
            name=original_name,
            organization_id=ORG_ID,
            description="original description",
        )
        updated_name = _unique("sdk-test-space-upd")
        try:
            updated = spaces_client.update(space=space.id, name=updated_name)
            assert updated.id == space.id
            assert updated.name == updated_name

            fetched = spaces_client.get(space=space.id)
            assert fetched.name == updated_name
        finally:
            spaces_client.delete(space=space.id)


class TestSpacesPrivateVisibility:
    """End-to-end flows for is_private on SpacesClient."""

    def test_create_public_space_has_is_private_false(
        self, spaces_client: Any
    ) -> None:
        """Spaces created without is_private default to public (is_private=False)."""
        name = _unique("sdk-test-space-pub")
        space = spaces_client.create(name=name, organization_id=ORG_ID)
        try:
            assert space.is_private is False
            fetched = spaces_client.get(space=space.id)
            assert fetched.is_private is False
        finally:
            spaces_client.delete(space=space.id)

    def test_create_private_space(self, spaces_client: Any) -> None:
        """Create a space with is_private=True; verify the flag is persisted."""
        name = _unique("sdk-test-space-priv")
        space = spaces_client.create(
            name=name, organization_id=ORG_ID, is_private=True
        )
        try:
            assert space.is_private is True
            fetched = spaces_client.get(space=space.id)
            assert fetched.is_private is True
        finally:
            spaces_client.delete(space=space.id)

    def test_update_space_toggle_to_private(self, spaces_client: Any) -> None:
        """Create a public space then toggle it to private via update."""
        name = _unique("sdk-test-space-toggle")
        space = spaces_client.create(name=name, organization_id=ORG_ID)
        try:
            assert space.is_private is False

            updated = spaces_client.update(space=space.id, is_private=True)
            assert updated.is_private is True

            fetched = spaces_client.get(space=space.id)
            assert fetched.is_private is True
        finally:
            spaces_client.delete(space=space.id)

    def test_update_space_toggle_back_to_public(
        self, spaces_client: Any
    ) -> None:
        """Create a private space then toggle it back to public via update."""
        name = _unique("sdk-test-space-unpub")
        space = spaces_client.create(
            name=name, organization_id=ORG_ID, is_private=True
        )
        try:
            assert space.is_private is True

            updated = spaces_client.update(space=space.id, is_private=False)
            assert updated.is_private is False

            fetched = spaces_client.get(space=space.id)
            assert fetched.is_private is False
        finally:
            spaces_client.delete(space=space.id)

    def test_update_name_preserves_is_private(self, spaces_client: Any) -> None:
        """Updating only the name does not change is_private."""
        name = _unique("sdk-test-space-pname")
        space = spaces_client.create(
            name=name, organization_id=ORG_ID, is_private=True
        )
        new_name = _unique("sdk-test-space-pname-upd")
        try:
            updated = spaces_client.update(space=space.id, name=new_name)
            assert updated.name == new_name
            assert updated.is_private is True
        finally:
            spaces_client.delete(space=space.id)
