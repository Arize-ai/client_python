"""Tests for arize.roles.types public re-exports."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import arize.roles.types as types_module
from arize._generated.api_client import (
    AlignmentPredictedEntityType,
    AlignmentRun,
    CreateAlignmentRunRequest,
    CreateRoleRequest,
    Span,
    SpanKind,
    UpdateRoleRequest,
)
from arize.roles.types import ListRolesResponse, Permission, Role


@pytest.mark.unit
def test_role_responses_preserve_unknown_permissions() -> None:
    """Preserve new permission names in both single-role and list responses."""
    payload = {"permissions": ["PROJECT_READ", "FUTURE_PERMISSION_EXAMPLE"]}
    role = Role.from_dict(payload)
    page = ListRolesResponse.from_dict({"roles": [payload]})

    assert role is not None
    assert page is not None and page.roles
    for decoded in (role, page.roles[0]):
        assert decoded.permissions is not None
        known, unknown = decoded.permissions
        assert known is Permission.PROJECT_READ
        assert type(unknown) is str
        assert unknown == "FUTURE_PERMISSION_EXAMPLE"


@pytest.mark.unit
def test_role_response_rejects_non_string_permission() -> None:
    """Only permission strings can be preserved in a response."""
    with pytest.raises(ValidationError, match=r"permissions\.0"):
        Role.model_validate({"permissions": [123]})


@pytest.mark.unit
def test_scalar_response_enum_preserves_unknown_value() -> None:
    """Span decoding accepts future kinds and preserves known enum members."""
    assert Span.model_validate({"kind": "LLM"}).kind is SpanKind.LLM
    assert Span.model_validate({"kind": "FUTURE_KIND"}).kind == "FUTURE_KIND"


@pytest.mark.unit
def test_shared_enum_remains_strict_in_requests() -> None:
    """Only the nested alignment response accepts a future entity type."""
    payload = {
        "predicted_entity": {"id": "test", "entity_type": "FUTURE_ENTITY"}
    }
    response = AlignmentRun.from_dict(payload)
    assert response is not None and response.predicted_entity is not None
    assert response.predicted_entity.entity_type == "FUTURE_ENTITY"
    with_extra = AlignmentRun.from_dict(
        {
            "predicted_entity": {
                **payload["predicted_entity"],
                "future_field": True,
            }
        }
    )
    assert with_extra is not None and with_extra.predicted_entity is not None
    assert with_extra.predicted_entity.entity_type == "FUTURE_ENTITY"

    with pytest.raises(ValidationError, match=r"predicted_entity\.entity_type"):
        CreateAlignmentRunRequest.model_validate(
            {
                "evaluator_version_id": "test",
                "dataset_version_id": "test",
                **payload,
            }
        )
    known = AlignmentRun.from_dict(
        {"predicted_entity": {"id": "test", "entity_type": "EXPERIMENT"}}
    )
    assert known is not None and known.predicted_entity is not None
    assert (
        known.predicted_entity.entity_type
        is AlignmentPredictedEntityType.EXPERIMENT
    )


@pytest.mark.unit
@pytest.mark.parametrize("model", [CreateRoleRequest, UpdateRoleRequest])
def test_role_requests_reject_unknown_permission(
    model: type[CreateRoleRequest] | type[UpdateRoleRequest],
) -> None:
    """Create and update requests still require a known permission."""
    with pytest.raises(ValidationError, match=r"permissions\.0"):
        model.model_validate(
            {"name": "Viewer", "permissions": ["FUTURE_PERMISSION_EXAMPLE"]}
        )


@pytest.mark.unit
class TestRolesTypes:
    """Tests for the roles types module re-exports."""

    def test_all_exports_are_accessible(self) -> None:
        """Every name in __all__ should be accessible as a module attribute."""
        for name in types_module.__all__:
            assert hasattr(types_module, name), f"{name} missing from module"
            assert getattr(types_module, name) is not None, f"{name} is None"

    def test_expected_names_in_all(self) -> None:
        """__all__ should contain the expected public type names."""
        assert "Permission" in types_module.__all__
        assert "Role" in types_module.__all__
        assert "ListRolesResponse" in types_module.__all__

    def test_permission_is_enum(self) -> None:
        from enum import Enum

        assert issubclass(Permission, Enum)

    def test_role_is_class(self) -> None:
        assert isinstance(Role, type)

    def test_roles_list_response_is_class(self) -> None:
        assert isinstance(ListRolesResponse, type)
