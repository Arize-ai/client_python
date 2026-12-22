"""Tests for arize.spaces.types public re-exports."""

from __future__ import annotations

from collections import UserDict
from unittest.mock import MagicMock

import pytest

import arize.spaces.types as types_module
from arize._generated.api_client.models.default_agent_runtime import (
    DefaultAgentRuntime,
)
from arize._generated.api_client.models.default_llm_integration import (
    DefaultLLMIntegration,
)
from arize._generated.api_client.models.list_space_users_response import (
    ListSpaceUsersResponse as GeneratedListSpaceUsersResponse,
)
from arize._generated.api_client.models.space import Space as GeneratedSpace
from arize._generated.api_client.models.space_role_assignment_type import (
    SpaceRoleAssignmentType,
)
from arize._generated.api_client.models.space_user import (
    SpaceUser as GeneratedSpaceUser,
)
from arize._generated.api_client.models.update_space_request import (
    UpdateSpaceRequest,
)
from arize.spaces.types import (
    CustomRoleLineageEntry,
    CustomSpaceRole,
    ListSpacesResponse,
    ListSpaceUsersResponse,
    PredefinedRoleLineageEntry,
    PredefinedRoleLineageEntryName,
    PredefinedSpaceRole,
    RoleLineageEntry,
    RoleResourceType,
    Space,
    SpaceMembership,
    SpaceUser,
    UserSpaceRole,
    UserType,
)


@pytest.mark.unit
class TestSpacesTypes:
    """Tests for the spaces types module re-exports."""

    def test_all_exports_are_accessible(self) -> None:
        """Every name in __all__ should be accessible as a module attribute."""
        for name in types_module.__all__:
            assert hasattr(types_module, name), f"{name} missing from module"
            assert getattr(types_module, name) is not None, f"{name} is None"

    def test_expected_names_in_all(self) -> None:
        """__all__ should contain the expected public type names."""
        assert "PredefinedSpaceRole" in types_module.__all__
        assert "CustomSpaceRole" in types_module.__all__
        assert "SpaceUser" in types_module.__all__
        assert "SpaceMembership" in types_module.__all__
        assert "Space" in types_module.__all__
        assert "ListSpacesResponse" in types_module.__all__

    def test_lineage_exports_are_in_all_and_importable(self) -> None:
        lineage_exports = [
            SpaceUser,
            ListSpaceUsersResponse,
            RoleLineageEntry,
            PredefinedRoleLineageEntry,
            PredefinedRoleLineageEntryName,
            CustomRoleLineageEntry,
            RoleResourceType,
            UserType,
        ]
        for export in lineage_exports:
            assert export.__name__ in types_module.__all__
            assert getattr(types_module, export.__name__) is export

    def test_space_is_class(self) -> None:
        assert isinstance(Space, type)

    def test_list_spaces_response_is_class(self) -> None:
        assert isinstance(ListSpacesResponse, type)

    def test_generated_space_serializes_all_settings_from_a_response(
        self,
    ) -> None:
        space = GeneratedSpace.from_dict(
            {
                "id": "space-1",
                "organization_id": "QWNjb3VudE9yZ2FuaXphdGlvbjox",
                "name": "space",
                "description": "",
                "created_at": "2026-10-12T00:00:00Z",
                "is_private": False,
                "default_llm_integration": {
                    "integration_id": "integration-1",
                    "model_name": "claude-sonnet-4",
                },
                "ml_models_enabled": True,
                "gradient_start_color": "#123456",
                "gradient_end_color": "#abcdef",
                "default_agent_runtime": {"integration_id": "runtime-1"},
            }
        )

        serialized = space.to_dict()
        assert serialized["default_llm_integration"] == {
            "integration_id": "integration-1",
            "model_name": "claude-sonnet-4",
        }
        assert serialized["ml_models_enabled"] is True
        assert serialized["gradient_start_color"] == "#123456"
        assert serialized["gradient_end_color"] == "#abcdef"
        assert serialized["default_agent_runtime"] == {
            "integration_id": "runtime-1"
        }

    def test_generated_patch_serialization_distinguishes_omitted_null_and_value(
        self,
    ) -> None:
        omitted = UpdateSpaceRequest().to_dict()
        cleared = UpdateSpaceRequest(
            default_llm_integration=None,
            default_agent_runtime=None,
        ).to_dict()
        configured = UpdateSpaceRequest(
            default_llm_integration=DefaultLLMIntegration(
                integration_id="integration-1",
                model_name="claude-sonnet-4",
            ),
            default_agent_runtime=DefaultAgentRuntime(
                integration_id="runtime-1"
            ),
        ).to_dict()

        assert "default_llm_integration" not in omitted
        assert "default_agent_runtime" not in omitted
        assert cleared["default_llm_integration"] is None
        assert cleared["default_agent_runtime"] is None
        assert configured["default_llm_integration"] == {
            "integration_id": "integration-1",
            "model_name": "claude-sonnet-4",
        }
        assert configured["default_agent_runtime"] == {
            "integration_id": "runtime-1"
        }


@pytest.mark.unit
class TestPredefinedSpaceRole:
    """Tests for the PredefinedSpaceRole convenience wrapper."""

    def test_is_pydantic_model(self) -> None:
        from pydantic import BaseModel

        assert issubclass(PredefinedSpaceRole, BaseModel)

    def test_type_field_defaults_to_predefined(self) -> None:
        # Regression: the hand-written Literal discriminator must stay in
        # lockstep with the generated enum value (guards against a recase
        # that isn't mirrored here).
        role = PredefinedSpaceRole(name=UserSpaceRole.MEMBER)
        assert role.type == SpaceRoleAssignmentType.PREDEFINED

    def test_accepts_all_space_roles(self) -> None:
        """PredefinedSpaceRole should accept every UserSpaceRole enum value."""
        for role_value in UserSpaceRole:
            role = PredefinedSpaceRole(name=role_value)
            assert role.name == role_value


@pytest.mark.unit
class TestCustomSpaceRole:
    """Tests for the CustomSpaceRole convenience wrapper."""

    def test_is_pydantic_model(self) -> None:
        from pydantic import BaseModel

        assert issubclass(CustomSpaceRole, BaseModel)

    def test_type_field_defaults_to_custom(self) -> None:
        role = CustomSpaceRole(id="role-xyz-42")
        assert role.type == SpaceRoleAssignmentType.CUSTOM

    def test_name_defaults_to_none(self) -> None:
        role = CustomSpaceRole(id="role-xyz-42")
        assert role.name is None

    def test_name_preserved_when_set(self) -> None:
        role = CustomSpaceRole(id="role-xyz-42", name="Space Viewer")
        assert role.name == "Space Viewer"


@pytest.mark.unit
class TestSpaceMembership:
    """Tests for SpaceMembership role coercion via field_validator."""

    def _make_role_assignment(self, actual_instance: object) -> MagicMock:
        from arize._generated.api_client.models.space_role_assignment import (
            SpaceRoleAssignment,
        )

        assignment = MagicMock(spec=SpaceRoleAssignment)
        assignment.actual_instance = actual_instance
        return assignment

    def test_coerce_role_predefined(self) -> None:
        from arize._generated.api_client.models.predefined_role_assignment import (
            PredefinedRoleAssignment,
        )

        predefined = MagicMock(spec=PredefinedRoleAssignment)
        predefined.name = UserSpaceRole.MEMBER
        assignment = self._make_role_assignment(predefined)

        membership = SpaceMembership(
            id="mem-2", user_id="user-2", space_id="space-2", role=assignment
        )

        assert membership.id == "mem-2"
        assert membership.user_id == "user-2"
        assert membership.space_id == "space-2"
        assert isinstance(membership.role, PredefinedSpaceRole)
        assert membership.role.name == UserSpaceRole.MEMBER

    def test_coerce_role_custom(self) -> None:
        from arize._generated.api_client.models.custom_role_assignment import (
            CustomRoleAssignment,
        )

        custom = MagicMock(spec=CustomRoleAssignment)
        custom.id = "custom-space-role-7"
        custom.name = "Space Operator"
        assignment = self._make_role_assignment(custom)

        membership = SpaceMembership(
            id="mem-2", user_id="user-2", space_id="space-2", role=assignment
        )

        assert isinstance(membership.role, CustomSpaceRole)
        assert membership.role.id == "custom-space-role-7"
        assert membership.role.name == "Space Operator"

    def test_coerce_role_unknown_raises(self) -> None:
        assignment = self._make_role_assignment(object())

        with pytest.raises(TypeError, match="Unknown role type"):
            SpaceMembership(
                id="mem-2",
                user_id="user-2",
                space_id="space-2",
                role=assignment,
            )


@pytest.mark.unit
class TestSpaceUser:
    def test_public_models_are_generated_models(self) -> None:
        assert SpaceUser is GeneratedSpaceUser
        assert ListSpaceUsersResponse is GeneratedListSpaceUsersResponse

    def test_generated_response_preserves_lineage_and_dataframe_support(
        self,
    ) -> None:
        response = ListSpaceUsersResponse.from_dict(
            {
                "users": [
                    {
                        "id": "user-1",
                        "name": "User 1",
                        "email": "user1@example.com",
                        "created_at": "2026-10-19T00:00:00Z",
                        "user_type": "HUMAN",
                        "status": "ACTIVE",
                        "roles": [
                            {
                                "type": "CUSTOM",
                                "id": "role-1",
                                "name": "AI Engineer",
                                "resource_type": "SPACE",
                            },
                            {
                                "type": "PREDEFINED",
                                "name": "ADMIN",
                                "resource_type": "ACCOUNT",
                            },
                        ],
                    }
                ],
                "pagination": {"has_more": False},
            }
        )
        assert response is not None
        assert response.users is not None
        assert response.users[0].roles is not None
        roles = response.users[0].roles
        assert roles[0].actual_instance.id == "role-1"
        assert roles[1].actual_instance.name == "ADMIN"
        frame = response.to_df()
        assert frame.iloc[0]["id"] == "user-1"
        assert frame.iloc[0]["user_type"] == "HUMAN"
        assert frame.iloc[0]["roles"] == [
            {
                "type": "CUSTOM",
                "id": "role-1",
                "name": "AI Engineer",
                "resource_type": "SPACE",
            },
            {"type": "PREDEFINED", "name": "ADMIN", "resource_type": "ACCOUNT"},
        ]

    def test_list_space_users_to_df_preserves_null_roles(self) -> None:
        """Null model roles remain null when null columns are retained."""
        response = ListSpaceUsersResponse(
            users=[SpaceUser(id="user-1", roles=None)]
        )

        frame = response.to_df(exclude_none=False)

        assert frame.iloc[0]["roles"] is None

    def test_list_space_users_to_df_preserves_plain_mapping_roles(self) -> None:
        """Mapping rows can provide plain role dictionaries."""
        role = {"type": "PREDEFINED", "name": "ADMIN", "resource_type": "SPACE"}
        row = UserDict({"id": "user-1", "roles": [role]})
        response = ListSpaceUsersResponse.model_construct(users=[row])

        frame = response.to_df()

        assert frame.iloc[0]["roles"] == [role]
