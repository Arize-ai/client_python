"""Unit tests for src/arize/spaces/client.py."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import Mock, create_autospec, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

from arize._generated.api_client import SpacesApi
from arize.constants.config import DEFAULT_LIST_LIMIT
from arize.spaces.client import SpacesClient
from arize.spaces.types import (
    PredefinedSpaceRole,
    SpaceMembership,
    UserSpaceRole,
    UserType,
)


@pytest.fixture(autouse=True)
def _stub_from_generated() -> Generator[None, None, None]:
    """Stub model_validate on domain types so tests that don't explicitly
    test conversion don't fail when the client calls it on a Mock API response.
    """
    with patch.object(SpaceMembership, "model_validate", return_value=Mock()):
        yield


@pytest.fixture
def mock_api() -> Mock:
    """Provide a mock SpacesApi instance."""
    return create_autospec(SpacesApi, instance=True)


@pytest.fixture
def spaces_client(mock_sdk_config: Mock, mock_api: Mock) -> SpacesClient:
    """Provide a SpacesClient with mocked internals."""
    with patch("arize._generated.api_client.SpacesApi", return_value=mock_api):
        return SpacesClient(
            sdk_config=mock_sdk_config,
            generated_client=Mock(),
        )


@pytest.mark.unit
class TestSpacesClientInit:
    """Tests for SpacesClient.__init__()."""

    def test_stores_sdk_config(
        self, mock_sdk_config: Mock, mock_api: Mock
    ) -> None:
        """Constructor should store sdk_config on the instance."""
        with patch(
            "arize._generated.api_client.SpacesApi", return_value=mock_api
        ):
            client = SpacesClient(
                sdk_config=mock_sdk_config,
                generated_client=Mock(),
            )
        assert client._sdk_config is mock_sdk_config

    def test_creates_spaces_api_with_generated_client(
        self, mock_sdk_config: Mock
    ) -> None:
        """Constructor should pass generated_client to SpacesApi."""
        mock_generated_client = Mock()
        with patch(
            "arize._generated.api_client.SpacesApi"
        ) as mock_spaces_api_cls:
            SpacesClient(
                sdk_config=mock_sdk_config,
                generated_client=mock_generated_client,
            )
        mock_spaces_api_cls.assert_called_once_with(mock_generated_client)


@pytest.mark.unit
class TestSpacesClientList:
    """Tests for SpacesClient.list()."""

    def test_list_calls_api_with_all_params(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """list() should pass organization, name, limit, and cursor to spaces_list."""
        spaces_client.list(
            organization_id="org-123",
            name="prod-space",
            limit=50,
            cursor="cursor-abc",
        )

        mock_api.list_spaces.assert_called_once_with(
            org_id="org-123",
            name="prod-space",
            limit=50,
            cursor="cursor-abc",
        )

    def test_list_defaults(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """list() should default organization_id/name/cursor to None and limit to 50."""
        spaces_client.list()

        mock_api.list_spaces.assert_called_once_with(
            org_id=None,
            name=None,
            limit=50,
            cursor=None,
        )

    def test_list_returns_api_response(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """list() should propagate the return value from spaces_list."""
        expected = Mock()
        mock_api.list_spaces.return_value = expected

        result = spaces_client.list()

        assert result is expected

    def test_list_emits_beta_prerelease_warning(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        spaces_client.list()

        assert any(
            "BETA" in record.message and "spaces.list" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
class TestSpacesClientGet:
    """Tests for SpacesClient.get()."""

    def test_get_calls_api_with_space_id(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """get() should resolve space and pass space_id to spaces_get."""
        spaces_client.get(space="U3BhY2U6OTA1MDoxSmtS")

        mock_api.get_space.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS"
        )

    def test_get_returns_api_response(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """get() should propagate the return value from spaces_get."""
        expected = Mock()
        mock_api.get_space.return_value = expected

        result = spaces_client.get(space="U3BhY2U6OTA1MDoxSmtS")

        assert result is expected


@pytest.mark.unit
class TestSpacesClientCreate:
    """Tests for SpacesClient.create()."""

    def test_create_builds_request_and_calls_api(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """create() should build CreateSpaceRequest and pass it to spaces_create."""
        with patch(
            "arize._generated.api_client.CreateSpaceRequest"
        ) as mock_request_cls:
            mock_body = Mock()
            mock_request_cls.return_value = mock_body

            spaces_client.create(
                name="my-space",
                organization_id="org-123",
                description="my description",
            )

        mock_request_cls.assert_called_once_with(
            name="my-space",
            organization_id="org-123",
            description="my description",
            is_private=None,
        )
        mock_api.create_space.assert_called_once_with(
            create_space_request=mock_body
        )

    def test_create_returns_api_response(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """create() should propagate the return value from spaces_create."""
        expected = Mock()
        mock_api.create_space.return_value = expected

        with patch("arize._generated.api_client.CreateSpaceRequest"):
            result = spaces_client.create(
                name="my-space",
                organization_id="org-123",
            )

        assert result is expected

    def test_create_with_is_private_true_passes_flag_to_api(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """create() should forward is_private=True to CreateSpaceRequest."""
        with patch(
            "arize._generated.api_client.CreateSpaceRequest"
        ) as mock_request_cls:
            mock_request_cls.return_value = Mock()

            spaces_client.create(
                name="priv-space",
                organization_id="org-123",
                is_private=True,
            )

        mock_request_cls.assert_called_once_with(
            name="priv-space",
            organization_id="org-123",
            description=None,
            is_private=True,
        )

    def test_create_emits_private_space_warning(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """create() should emit a warning when is_private=True."""
        caplog.set_level(logging.WARNING)

        with patch("arize._generated.api_client.CreateSpaceRequest"):
            spaces_client.create(
                name="priv-space",
                organization_id="org-123",
                is_private=True,
            )

        assert any(
            "spaces.create" in record.message
            and "private" in record.message.lower()
            for record in caplog.records
        )

    def test_create_no_private_space_warning_when_not_private(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """create() should not emit a private-space warning when is_private is False."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        with patch("arize._generated.api_client.CreateSpaceRequest"):
            spaces_client.create(
                name="pub-space",
                organization_id="org-123",
                is_private=False,
            )

        assert not any(
            "private" in record.message.lower()
            and "spaces.create" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
class TestSpacesClientDelete:
    """Tests for SpacesClient.delete()."""

    def test_delete_calls_api_with_space_id(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """delete() should resolve space and pass space_id to spaces_delete."""
        spaces_client.delete(space="U3BhY2U6OTA1MDoxSmtS")

        mock_api.delete_space.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS"
        )

    def test_delete_returns_none(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """delete() should return None on success (204 response)."""
        mock_api.delete_space.return_value = None

        result = spaces_client.delete(space="U3BhY2U6OTA1MDoxSmtS")

        assert result is None

    def test_delete_emits_beta_prerelease_warning(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        spaces_client.delete(space="U3BhY2U6OTA1MDoxSmtS")

        assert any(
            "BETA" in record.message and "spaces.delete" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
class TestSpacesClientUpdate:
    """Tests for SpacesClient.update()."""

    def test_update_raises_when_no_fields_provided(
        self, spaces_client: SpacesClient
    ) -> None:
        """update() should raise if neither name nor description is provided."""
        with pytest.raises(
            ValueError,
            match="At least one field to update must be provided",
        ):
            spaces_client.update(space="U3BhY2U6OTA1MDoxSmtS")

    def test_update_raises_when_only_none_is_private_is_provided(
        self, spaces_client: SpacesClient
    ) -> None:
        """update() should treat is_private=None as an omitted field."""
        with pytest.raises(
            ValueError,
            match="At least one field to update must be provided",
        ):
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                is_private=None,
            )

    def test_update_builds_request_and_calls_api(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """update() should build UpdateSpaceRequest and pass it to spaces_update."""
        with patch(
            "arize._generated.api_client.UpdateSpaceRequest"
        ) as mock_request_cls:
            mock_body = Mock()
            mock_request_cls.return_value = mock_body

            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                name="updated-space",
                description="updated description",
            )

        mock_request_cls.assert_called_once_with(
            name="updated-space",
            description="updated description",
        )
        mock_api.update_space.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS",
            update_space_request=mock_body,
        )

    def test_update_returns_api_response(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """update() should propagate the return value from spaces_update."""
        expected = Mock()
        mock_api.update_space.return_value = expected

        with patch("arize._generated.api_client.UpdateSpaceRequest"):
            result = spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                name="updated-space",
            )

        assert result is expected

    def test_update_with_only_is_private_does_not_raise(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """update() with only is_private provided should not raise ValueError."""
        with patch("arize._generated.api_client.UpdateSpaceRequest"):
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                is_private=True,
            )

        mock_api.update_space.assert_called_once()

    def test_update_with_is_private_true_passes_flag_to_api(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """update() should forward is_private=True to UpdateSpaceRequest."""
        with patch(
            "arize._generated.api_client.UpdateSpaceRequest"
        ) as mock_request_cls:
            mock_request_cls.return_value = Mock()

            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                is_private=True,
            )

        mock_request_cls.assert_called_once_with(
            is_private=True,
        )

    def test_update_clears_description_when_explicitly_none(
        self, spaces_client: SpacesClient
    ) -> None:
        """update() should send null when clearing a description."""
        with patch(
            "arize._generated.api_client.UpdateSpaceRequest"
        ) as mock_request_cls:
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                description=None,
            )

        mock_request_cls.assert_called_once_with(description=None)

    def test_update_omits_none_is_private_to_preserve_visibility(
        self, spaces_client: SpacesClient
    ) -> None:
        """update() should omit is_private=None rather than clear visibility."""
        with patch(
            "arize._generated.api_client.UpdateSpaceRequest"
        ) as mock_request_cls:
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                name="updated-space",
                is_private=None,
            )

        mock_request_cls.assert_called_once_with(name="updated-space")

    def test_update_retains_false_is_private(
        self, spaces_client: SpacesClient
    ) -> None:
        """update() should send False when making a space public."""
        with patch(
            "arize._generated.api_client.UpdateSpaceRequest"
        ) as mock_request_cls:
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                is_private=False,
            )

        mock_request_cls.assert_called_once_with(is_private=False)

    def test_update_request_omits_unset_description(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """A name-only update should not serialize the default description."""
        spaces_client.update(
            space="U3BhY2U6OTA1MDoxSmtS",
            name="updated-space",
        )

        body = mock_api.update_space.call_args.kwargs["update_space_request"]

        assert body.model_fields_set == {"name"}
        assert body.to_dict() == {"name": "updated-space"}

    def test_update_request_serializes_none_description_as_clear(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """An explicit null description should remain in the wire payload."""
        spaces_client.update(
            space="U3BhY2U6OTA1MDoxSmtS",
            description=None,
        )

        body = mock_api.update_space.call_args.kwargs["update_space_request"]

        assert body.model_fields_set == {"description"}
        assert body.to_dict() == {"description": None}

    def test_update_request_serializes_concrete_visibility_value(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """A concrete visibility value should remain in the wire payload."""
        spaces_client.update(
            space="U3BhY2U6OTA1MDoxSmtS",
            is_private=False,
        )

        body = mock_api.update_space.call_args.kwargs["update_space_request"]

        assert body.model_fields_set == {"is_private"}
        assert body.to_dict() == {"is_private": False}

    def test_update_emits_private_space_warning(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """update() should emit a warning when is_private=True."""
        caplog.set_level(logging.WARNING)

        with patch("arize._generated.api_client.UpdateSpaceRequest"):
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                is_private=True,
            )

        assert any(
            "spaces.update" in record.message
            and "private" in record.message.lower()
            for record in caplog.records
        )

    def test_update_no_private_space_warning_when_making_public(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """update() should not emit a private-space warning when is_private=False."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        with patch("arize._generated.api_client.UpdateSpaceRequest"):
            spaces_client.update(
                space="U3BhY2U6OTA1MDoxSmtS",
                is_private=False,
            )

        assert not any(
            "private" in record.message.lower()
            and "spaces.update" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
class TestSpacesClientAddUser:
    """Tests for SpacesClient.add_user()."""

    def test_add_user_with_predefined_role_calls_api(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """add_user() with PredefinedSpaceRole should wrap it in SpaceRoleAssignment."""
        role = PredefinedSpaceRole(name=UserSpaceRole.MEMBER)
        with (
            patch(
                "arize._generated.api_client.AddSpaceUserRequest"
            ) as mock_input_cls,
            patch(
                "arize._generated.api_client.SpaceRoleAssignmentRequest"
            ) as mock_role_cls,
            patch(
                "arize._generated.api_client.PredefinedRoleAssignmentRequest"
            ) as mock_pred_cls,
        ):
            mock_body = Mock()
            mock_input_cls.return_value = mock_body
            mock_role = Mock()
            mock_role_cls.return_value = mock_role
            mock_gen_role = Mock()
            mock_pred_cls.return_value = mock_gen_role

            spaces_client.add_user(
                space="U3BhY2U6OTA1MDoxSmtS",
                user_id="VXNlcjoxMjM0NQ==",
                role=role,
            )

        mock_pred_cls.assert_called_once()
        mock_role_cls.assert_called_once_with(mock_gen_role)
        mock_input_cls.assert_called_once_with(
            user_id="VXNlcjoxMjM0NQ==",
            role=mock_role,
        )
        mock_api.add_space_user.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS",
            add_space_user_request=mock_body,
        )

    def test_add_user_returns_domain_membership(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """add_user() should convert the raw API response to a domain SpaceMembership."""
        raw = Mock()
        mock_api.add_space_user.return_value = raw
        domain = Mock()

        with (
            patch("arize._generated.api_client.AddSpaceUserRequest"),
            patch("arize._generated.api_client.SpaceRoleAssignmentRequest"),
            patch.object(
                SpaceMembership, "model_validate", return_value=domain
            ) as mock_conv,
        ):
            result = spaces_client.add_user(
                space="U3BhY2U6OTA1MDoxSmtS",
                user_id="VXNlcjoxMjM0NQ==",
                role=PredefinedSpaceRole(name=UserSpaceRole.MEMBER),
            )

        mock_conv.assert_called_once_with(raw, from_attributes=True)
        assert result is domain

    def test_add_user_emits_beta_prerelease_warning(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        with (
            patch("arize._generated.api_client.AddSpaceUserRequest"),
            patch("arize._generated.api_client.SpaceRoleAssignmentRequest"),
        ):
            spaces_client.add_user(
                space="U3BhY2U6OTA1MDoxSmtS",
                user_id="VXNlcjoxMjM0NQ==",
                role=PredefinedSpaceRole(name=UserSpaceRole.MEMBER),
            )

        assert any(
            "BETA" in record.message and "spaces.add_user" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
class TestSpacesClientListUsers:
    """Tests for SpacesClient.list_users()."""

    def test_list_users_passes_user_type_filter(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """list_users() should forward the user type filter to the API."""
        spaces_client.list_users(space="U3BhY2U6OTA1MDoxSmtS", user_type="BOT")
        mock_api.list_space_users.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS",
            limit=DEFAULT_LIST_LIMIT,
            cursor=None,
            user_type=UserType.BOT,
        )

    def test_list_users_calls_api_with_space_id_and_limit(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """list_users() should pass space_id and limit to list_space_users."""
        mock_api.list_space_users.return_value = Mock(
            users=[], pagination=Mock()
        )

        spaces_client.list_users(
            space="U3BhY2U6OTA1MDoxSmtS", limit=10, cursor="abc"
        )

        mock_api.list_space_users.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS",
            limit=10,
            cursor="abc",
            user_type=None,
        )

    def test_list_users_default_limit(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        """list_users() should use the shared default list limit."""
        mock_api.list_space_users.return_value = Mock(
            users=[], pagination=Mock()
        )

        spaces_client.list_users(space="U3BhY2U6OTA1MDoxSmtS")

        mock_api.list_space_users.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS",
            limit=DEFAULT_LIST_LIMIT,
            cursor=None,
            user_type=None,
        )

    def test_list_users_returns_generated_response(
        self, spaces_client: SpacesClient, mock_api: Mock
    ) -> None:
        response = Mock()
        mock_api.list_space_users.return_value = response

        result = spaces_client.list_users(space="U3BhY2U6OTA1MDoxSmtS")

        assert result is response

    def test_list_users_emits_alpha_prerelease_warning(
        self,
        spaces_client: SpacesClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the ALPHA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)
        mock_api = spaces_client._api
        mock_api.list_space_users.return_value = Mock(
            users=[], pagination=Mock()
        )

        spaces_client.list_users(space="U3BhY2U6OTA1MDoxSmtS")

        assert any(
            "ALPHA" in record.message and "spaces.list_users" in record.message
            for record in caplog.records
        )
