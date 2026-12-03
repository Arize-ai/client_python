"""Tests for arize.users.types public re-exports."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

import arize.users.types as types_module
from arize._generated import api_client as gen
from arize._generated.api_client.models.pagination_metadata import (
    PaginationMetadata,
)
from arize._generated.api_client.models.user_role_assignment_type import (
    UserRoleAssignmentType,
)
from arize.organizations.types import OrganizationMembership, PredefinedOrgRole
from arize.organizations.types import UnfamiliarPredefinedRole as OrgFallback
from arize.spaces.types import PredefinedSpaceRole, SpaceMembership
from arize.spaces.types import UnfamiliarPredefinedRole as SpaceFallback
from arize.users.types import (
    CreateUserRequest,
    CreateUserResponse,
    CustomUserRole,
    InviteMode,
    ListUsersResponse,
    PredefinedUserRole,
    UnfamiliarPredefinedRole,
    UpdateUserRequest,
    User,
    UserRole,
    UserStatus,
)

# `datetime` and `PaginationMetadata` are imported only under TYPE_CHECKING in
# users/types.py, so Pydantic v2 cannot resolve them at runtime without help.
User.model_rebuild(_types_namespace={"datetime": datetime})
CreateUserResponse.model_rebuild(_types_namespace={"datetime": datetime})
ListUsersResponse.model_rebuild(
    _types_namespace={
        "datetime": datetime,
        "PaginationMetadata": PaginationMetadata,
    }
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("generated_type", "response_type", "request_role_type", "fallback_type"),
    [
        (gen.User, User, PredefinedUserRole, UnfamiliarPredefinedRole),
        (
            gen.SpaceMembership,
            SpaceMembership,
            PredefinedSpaceRole,
            SpaceFallback,
        ),
        (
            gen.OrganizationMembership,
            OrganizationMembership,
            PredefinedOrgRole,
            OrgFallback,
        ),
    ],
)
def test_future_predefined_role_survives_public_response(
    generated_type, response_type, request_role_type, fallback_type
) -> None:
    payload = {"role": {"type": "PREDEFINED", "name": "FUTURE_ROLE"}}
    raw = generated_type.from_dict(payload)
    response = response_type.model_validate(raw, from_attributes=True)
    assert isinstance(response.role, fallback_type)
    assert type(response.role.name) is str
    assert response.role.name == "FUTURE_ROLE"
    assert str(response.role) == "FUTURE_ROLE"
    assert (
        response_type.model_validate(response.model_dump()).role
        == response.role
    )

    with pytest.raises(ValidationError):
        request_role_type(name="FUTURE_ROLE")
    with pytest.raises(ValidationError):
        response_type.model_validate(
            {"role": {"type": "PREDEFINED", "name": 42}}
        )
    with pytest.raises(ValidationError):
        response_type.model_validate({"role": {"name": "FUTURE_ROLE"}})


@pytest.mark.unit
def test_future_user_status_and_invite_mode_survive_public_response() -> None:
    raw = gen.CreateUserResponse.from_dict(
        {"status": "FUTURE_STATUS", "invite_mode": "FUTURE_INVITE"}
    )
    response = CreateUserResponse.model_validate(raw, from_attributes=True)
    assert type(response.status) is str
    assert response.status == "FUTURE_STATUS"
    assert type(response.invite_mode) is str
    assert response.invite_mode == "FUTURE_INVITE"
    assert User.model_validate({"status": "ACTIVE"}).status is UserStatus.ACTIVE
    with pytest.raises(ValidationError):
        User.model_validate({"status": 42})


@pytest.mark.unit
class TestUsersTypes:
    """Tests for the users types module re-exports."""

    def test_all_exports_are_accessible(self) -> None:
        """Every name in __all__ should be accessible as a module attribute."""
        for name in types_module.__all__:
            assert hasattr(types_module, name), f"{name} missing from module"
            assert getattr(types_module, name) is not None, f"{name} is None"

    def test_expected_names_in_all(self) -> None:
        """__all__ should contain the expected public type names."""
        assert "PredefinedUserRole" in types_module.__all__
        assert "CustomUserRole" in types_module.__all__
        assert "CreateUserRequest" in types_module.__all__
        assert "User" in types_module.__all__
        assert "CreateUserResponse" in types_module.__all__
        assert "UserRole" in types_module.__all__
        assert "UserStatus" in types_module.__all__
        assert "UpdateUserRequest" in types_module.__all__
        assert "ListUsersResponse" in types_module.__all__

    def test_user_is_class(self) -> None:
        assert isinstance(User, type)

    def test_create_user_request_is_class(self) -> None:
        assert isinstance(CreateUserRequest, type)

    def test_create_user_response_is_class(self) -> None:
        assert isinstance(CreateUserResponse, type)

    def test_user_role_is_class(self) -> None:
        assert isinstance(UserRole, type)

    def test_user_status_is_class(self) -> None:
        assert isinstance(UserStatus, type)

    def test_update_user_request_is_class(self) -> None:
        assert isinstance(UpdateUserRequest, type)

    def test_list_users_response_is_class(self) -> None:
        assert isinstance(ListUsersResponse, type)


@pytest.mark.unit
class TestPredefinedUserRole:
    """Tests for the PredefinedUserRole convenience wrapper."""

    def test_is_pydantic_model(self) -> None:
        """PredefinedUserRole should be a Pydantic BaseModel subclass."""
        from pydantic import BaseModel

        assert issubclass(PredefinedUserRole, BaseModel)

    def test_type_field_defaults_to_predefined(self) -> None:
        """Type field should default to the PREDEFINED discriminator.

        Regression: the hand-written Literal discriminator must stay in
        lockstep with the generated enum value (guards against a recase
        that isn't mirrored here).
        """
        role = PredefinedUserRole(name=UserRole.MEMBER)
        assert role.type == UserRoleAssignmentType.PREDEFINED

    def test_accepts_all_user_roles(self) -> None:
        """PredefinedUserRole should accept every UserRole enum value."""
        for role_value in UserRole:
            role = PredefinedUserRole(name=role_value)
            assert role.name == role_value


@pytest.mark.unit
class TestCustomUserRole:
    """Tests for the CustomUserRole convenience wrapper."""

    def test_is_pydantic_model(self) -> None:
        """CustomUserRole should be a Pydantic BaseModel subclass."""
        from pydantic import BaseModel

        assert issubclass(CustomUserRole, BaseModel)

    def test_type_field_defaults_to_custom(self) -> None:
        """Type field should default to the CUSTOM discriminator."""
        role = CustomUserRole(id="role-abc-123")
        assert role.type == UserRoleAssignmentType.CUSTOM

    def test_name_defaults_to_none(self) -> None:
        """Name should be optional, defaulting to None."""
        role = CustomUserRole(id="role-abc-123")
        assert role.name is None

    def test_name_preserved_when_set(self) -> None:
        """Name should be stored when provided."""
        role = CustomUserRole(id="role-abc-123", name="My Custom Role")
        assert role.name == "My Custom Role"


@pytest.mark.unit
class TestUser:
    """Tests for User role coercion via field_validator."""

    def _make_role_assignment(self, actual_instance: object) -> MagicMock:
        from arize._generated.api_client.models.user_role_assignment import (
            UserRoleAssignment,
        )

        assignment = MagicMock(spec=UserRoleAssignment)
        assignment.actual_instance = actual_instance
        return assignment

    def test_coerce_role_predefined(self) -> None:
        from arize._generated.api_client.models.predefined_user_role_assignment import (
            PredefinedUserRoleAssignment,
        )

        predefined = MagicMock(spec=PredefinedUserRoleAssignment)
        predefined.name = UserRole.ADMIN
        assignment = self._make_role_assignment(predefined)

        user = User(
            id="user-42",
            name="Alice",
            email="alice@example.com",
            created_at=datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
            status=UserStatus.ACTIVE,
            role=assignment,
            is_developer=True,
        )

        assert isinstance(user.role, PredefinedUserRole)
        assert user.role.name == UserRole.ADMIN

    def test_coerce_role_custom(self) -> None:
        from arize._generated.api_client.models.custom_user_role_assignment import (
            CustomUserRoleAssignment,
        )

        custom = MagicMock(spec=CustomUserRoleAssignment)
        custom.id = "custom-role-5"
        custom.name = "Power User"
        assignment = self._make_role_assignment(custom)

        user = User(
            id="user-42",
            name="Alice",
            email="alice@example.com",
            created_at=datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
            status=UserStatus.ACTIVE,
            role=assignment,
            is_developer=True,
        )

        assert isinstance(user.role, CustomUserRole)
        assert user.role.id == "custom-role-5"
        assert user.role.name == "Power User"

    def test_coerce_role_unknown_raises(self) -> None:
        assignment = self._make_role_assignment(object())

        with pytest.raises(Exception, match="Unknown role type"):
            User(
                id="user-42",
                name="Alice",
                email="alice@example.com",
                created_at=datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
                status=UserStatus.ACTIVE,
                role=assignment,
                is_developer=True,
            )

    def test_user_fields_preserved(self) -> None:
        from arize._generated.api_client.models.predefined_user_role_assignment import (
            PredefinedUserRoleAssignment,
        )

        predefined = MagicMock(spec=PredefinedUserRoleAssignment)
        predefined.name = UserRole.MEMBER
        assignment = self._make_role_assignment(predefined)

        user = User(
            id="user-42",
            name="Alice",
            email="alice@example.com",
            created_at=datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
            status=UserStatus.ACTIVE,
            role=assignment,
            is_developer=True,
        )

        assert user.id == "user-42"
        assert user.name == "Alice"
        assert user.email == "alice@example.com"
        assert user.status == UserStatus.ACTIVE
        assert user.is_developer is True
        assert isinstance(user.role, PredefinedUserRole)
        assert user.role.name == UserRole.MEMBER


@pytest.mark.unit
class TestCreateUserResponse:
    """Tests for CreateUserResponse, the domain return type of UsersClient.create()."""

    def test_is_subclass_of_user(self) -> None:
        assert issubclass(CreateUserResponse, User)

    def test_surfaces_temporary_password(self) -> None:
        """Regression test for the create() SDK bug that silently dropped
        temporary_password: CreateUserResponse must carry it through.
        """
        from arize._generated.api_client.models.predefined_user_role_assignment import (
            PredefinedUserRoleAssignment,
        )

        predefined = MagicMock(spec=PredefinedUserRoleAssignment)
        predefined.name = UserRole.MEMBER
        assignment = self._make_role_assignment(predefined)

        result = CreateUserResponse(
            id="user-1",
            name="Jane Smith",
            email="jane@example.com",
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            status=UserStatus.ACTIVE,
            role=assignment,
            is_developer=True,
            invite_mode=InviteMode.TEMPORARY_PASSWORD,
            temporary_password="tmp-pw-xyz",  # noqa: S106
        )

        assert result.invite_mode == InviteMode.TEMPORARY_PASSWORD
        assert result.temporary_password == "tmp-pw-xyz"  # noqa: S105
        assert isinstance(result.role, PredefinedUserRole)

    def test_temporary_password_defaults_to_none(self) -> None:
        """No temporary_password is issued outside TEMPORARY_PASSWORD invites."""
        result = CreateUserResponse(
            id="user-1",
            name="Jane Smith",
            email="jane@example.com",
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            status=UserStatus.ACTIVE,
            role=PredefinedUserRole(name=UserRole.MEMBER),
            is_developer=True,
            invite_mode=InviteMode.EMAIL_LINK,
        )

        assert result.temporary_password is None

    def _make_role_assignment(self, actual_instance: object) -> MagicMock:
        from arize._generated.api_client.models.user_role_assignment import (
            UserRoleAssignment,
        )

        assignment = MagicMock(spec=UserRoleAssignment)
        assignment.actual_instance = actual_instance
        return assignment


@pytest.mark.unit
class TestListUsersResponse:
    """Tests for ListUsersResponse."""

    def _make_user(self, role_name: UserRole = UserRole.MEMBER) -> User:
        return User(
            id="u-1",
            name="Bob",
            email="bob@example.com",
            created_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
            status=UserStatus.ACTIVE,
            role=PredefinedUserRole(name=role_name),
            is_developer=False,
        )

    def _make_pagination(self) -> PaginationMetadata:
        return PaginationMetadata(has_more=False, next_cursor=None)

    def test_from_generated_maps_users(self) -> None:
        pagination = self._make_pagination()
        users = [self._make_user(), self._make_user(UserRole.ADMIN)]

        result = ListUsersResponse(users=users, pagination=pagination)

        assert len(result.users) == 2
        assert result.pagination == pagination
        assert all(isinstance(u, User) for u in result.users)

    def test_from_generated_handles_none_users(self) -> None:
        pagination = self._make_pagination()

        result = ListUsersResponse(users=[], pagination=pagination)

        assert result.users == []
        assert result.pagination == pagination
