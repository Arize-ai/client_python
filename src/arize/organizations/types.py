"""Public type re-exports and SDK-facing role types for the organizations subdomain.

Domain role types (``PredefinedOrgRole``, ``CustomOrgRole``) subclass the
strict ``*Request`` schemas and are used as inputs to write methods. They are
also produced by ``OrganizationMembership._coerce_role`` when deserializing
responses.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from arize._generated.api_client.models.add_organization_user_request import (
    AddOrganizationUserRequest,
)
from arize._generated.api_client.models.list_organizations_response import (
    ListOrganizationsResponse,
)
from arize._generated.api_client.models.organization import Organization
from arize._generated.api_client.models.organization_custom_role_assignment import (
    OrganizationCustomRoleAssignment,
)
from arize._generated.api_client.models.organization_custom_role_assignment_request import (
    OrganizationCustomRoleAssignmentRequest,
)
from arize._generated.api_client.models.organization_predefined_role_assignment import (
    OrganizationPredefinedRoleAssignment,
)
from arize._generated.api_client.models.organization_predefined_role_assignment_request import (
    OrganizationPredefinedRoleAssignmentRequest,
)
from arize._generated.api_client.models.organization_role import (
    OrganizationRole,
)
from arize._generated.api_client.models.organization_role_assignment import (
    OrganizationRoleAssignment,
)
from arize.utils.response import (
    ResponseRole,
    UnfamiliarPredefinedRole,
    coerce_response_role,
)


class PredefinedOrgRole(OrganizationPredefinedRoleAssignmentRequest):
    """A predefined organization role assignment.

    The ``type`` discriminator is set to ``"PREDEFINED"`` automatically.

    Args:
        name: The predefined role name (``"ADMIN"``, ``"MEMBER"``,
            ``"READ_ONLY"``, or ``"ANNOTATOR"``).
    """

    type: Literal["PREDEFINED"] = "PREDEFINED"  # type: ignore[assignment]

    def __str__(self) -> str:
        """Return the role name as a string."""
        return self.name.value


class CustomOrgRole(OrganizationCustomRoleAssignmentRequest):
    """A custom RBAC role assignment for an organization.

    The ``type`` discriminator is set to ``"CUSTOM"`` automatically.

    Args:
        id: The unique identifier of the custom RBAC role.
        name: Human-readable name of the custom role (returned in responses
            only; ignored on input).
    """

    # name is a response-only field not present in OrganizationCustomRoleAssignmentRequest;
    # carried here so __str__ can display it when available.
    name: str | None = None
    type: Literal["CUSTOM"] = "CUSTOM"  # type: ignore[assignment]

    def __str__(self) -> str:
        """Return the role name if available, otherwise the role id."""
        return self.name if self.name is not None else self.id


_OrgRoleField = Annotated[
    PredefinedOrgRole | CustomOrgRole,
    Field(discriminator="type"),
]


class OrganizationMembership(BaseModel):
    """An organization membership record with domain-typed role."""

    id: str | None = None
    user_id: str | None = None
    organization_id: str | None = None
    role: ResponseRole[_OrgRoleField] | None = None

    @field_validator("role", mode="before")
    @classmethod
    def _coerce_role(cls, v: object) -> object:
        return coerce_response_role(
            v,
            wrapper_type=OrganizationRoleAssignment,
            predefined_response_type=OrganizationPredefinedRoleAssignment,
            custom_response_type=OrganizationCustomRoleAssignment,
            predefined_type=PredefinedOrgRole,
            custom_type=CustomOrgRole,
        )


__all__ = [
    "AddOrganizationUserRequest",
    "CustomOrgRole",
    "ListOrganizationsResponse",
    "Organization",
    "OrganizationMembership",
    "OrganizationRole",
    "PredefinedOrgRole",
    "UnfamiliarPredefinedRole",
]
