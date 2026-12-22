"""Client implementation for managing spaces in the Arize platform."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from arize.constants.config import DEFAULT_LIST_LIMIT
from arize.pre_releases import ReleaseStage, prerelease_endpoint
from arize.spaces.types import SpaceMembership, UserType
from arize.utils.resolve import _find_space_id
from arize.utils.unset import _UNSET, UNSET, is_provided

if TYPE_CHECKING:
    from arize._generated.api_client.api_client import ApiClient
    from arize.config import SDKConfiguration
    from arize.spaces.types import (
        CustomSpaceRole,
        DefaultAgentRuntime,
        DefaultLLMIntegration,
        ListSpacesResponse,
        ListSpaceUsersResponse,
        PredefinedSpaceRole,
        Space,
    )

logger = logging.getLogger(__name__)


class SpacesClient:
    """Client for managing Arize spaces.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.

    The spaces client is a thin wrapper around the generated REST API client,
    using the shared generated API client owned by
    :class:`arize.config.SDKConfiguration`.
    """

    def __init__(
        self, *, sdk_config: SDKConfiguration, generated_client: ApiClient
    ) -> None:
        """
        Args:
            sdk_config: Resolved SDK configuration.
            generated_client: Shared generated API client instance.
        """  # noqa: D205, D212
        self._sdk_config = sdk_config

        # Import at runtime so it's still lazy and extras-gated by the parent
        from arize._generated import api_client as gen

        # Use the provided client directly
        self._api = gen.SpacesApi(generated_client)

    @prerelease_endpoint(key="spaces.list", stage=ReleaseStage.BETA)
    def list(
        self,
        *,
        organization_id: str | None = None,
        name: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListSpacesResponse:
        """List spaces the user has access to.

        This endpoint supports cursor-based pagination. When provided,
        ``organization_id`` filters results to a particular organization.
        ``name`` filters results to spaces whose name contains the given
        substring (case-insensitive).

        Args:
            organization_id: Optional organization ID to filter results.
            name: Optional case-insensitive substring filter on space name.
            limit: Maximum number of spaces to return. The server may enforce
                an upper bound.
            cursor: Opaque pagination cursor from a previous response.

        Returns:
            A paginated space list response from the Arize REST API.

        Raises:
            ApiException: If the API request fails.
        """
        return self._api.list_spaces(
            org_id=organization_id,
            name=name,
            limit=limit,
            cursor=cursor,
        )

    @prerelease_endpoint(key="spaces.get", stage=ReleaseStage.BETA)
    def get(self, *, space: str) -> Space:
        """Get a space by ID or name.

        Args:
            space: Space ID or name to retrieve.

        Returns:
            The space object.

        Raises:
            ApiException: If the API request fails
                (for example, space not found).
        """
        space_id = _find_space_id(self._api, space)
        return self._api.get_space(space_id=space_id)

    @prerelease_endpoint(key="spaces.create", stage=ReleaseStage.BETA)
    def create(
        self,
        *,
        name: str,
        organization_id: str,
        description: str | None = None,
        is_private: bool | None = None,
    ) -> Space:
        """Create a new space.

        Space names must be unique within the target organization.

        Args:
            name: Space name (must be unique within ``organization_id``).
            organization_id: Organization ID to create the space in.
            description: Optional description of the space's purpose.
            is_private: Whether to create the space as private. Private spaces
                are only visible to their members and account/org/space admins.
                Defaults to ``False`` (public) if omitted.

        Returns:
            The created space object.

        Raises:
            ApiException: If the API request fails.
        """
        if is_private:
            logger.warning(
                "spaces.create: private spaces restrict visibility to space "
                "members and admins. Ensure members are added before the "
                "space becomes inaccessible to other users."
            )

        from arize._generated import api_client as gen

        body = gen.CreateSpaceRequest(
            name=name,
            organization_id=organization_id,
            description=description,
            is_private=is_private,
        )
        return self._api.create_space(create_space_request=body)

    @prerelease_endpoint(key="spaces.delete", stage=ReleaseStage.BETA)
    def delete(self, *, space: str) -> None:
        """Delete a space by ID or name.

        This operation is irreversible. It deletes the space and all resources
        that belong to it (models, monitors, dashboards, datasets, custom
        metrics, etc).

        Args:
            space: Space ID or name to delete.

        Returns:
            This method returns None on success (204 No Content response).

        Raises:
            ApiException: If the API request fails
                (for example, space not found or insufficient permissions).
        """
        space_id = _find_space_id(self._api, space)
        return self._api.delete_space(space_id=space_id)

    @prerelease_endpoint(key="spaces.update", stage=ReleaseStage.BETA)
    def update(
        self,
        *,
        space: str,
        name: str | UNSET = _UNSET,
        description: str | None | UNSET = _UNSET,
        is_private: bool | UNSET = _UNSET,
        default_llm_integration: DefaultLLMIntegration | None | UNSET = _UNSET,
        ml_models_enabled: bool | UNSET = _UNSET,
        gradient_start_color: str | UNSET = _UNSET,
        gradient_end_color: str | UNSET = _UNSET,
        default_agent_runtime: DefaultAgentRuntime | None | UNSET = _UNSET,
    ) -> Space:
        """Update a space by ID or name.

        Only fields you pass are sent to the server. Omitted fields are left
        unchanged; pass ``None`` for ``description`` to clear it.

        Args:
            space: Space ID or name to update.
            name: Updated name for the space. Omit it to preserve the name.
            description: Updated description for the space. Pass ``None`` to
                clear the existing description.
            is_private: Updated visibility for the space. Set to ``True`` to
                make the space private (visible only to members and admins), or
                ``False`` to make it public. Omit it to preserve visibility.
            default_llm_integration: Default LLM integration and model. Pass
                ``None`` to clear it; omit it to preserve the current value.
            ml_models_enabled: Whether ML models are enabled. Omit it to
                preserve the current value.
            gradient_start_color: Avatar gradient starting color. Omit it to
                preserve the current value.
            gradient_end_color: Avatar gradient ending color. Omit it to
                preserve the current value.
            default_agent_runtime: Default agent-runtime integration. Pass
                ``None`` to clear it; omit it to preserve the current value.

        Returns:
            The updated space object.

        Raises:
            ValueError: If no field to update is provided, or ``name`` or
                ``is_private`` is explicitly set to ``None``.
            ApiException: If the API request fails
                (for example, space not found or insufficient permissions).
        """
        kwargs: dict[str, Any] = {}
        if name is None:
            raise ValueError("name cannot be None")
        if is_private is None:
            raise ValueError("is_private cannot be None")
        if is_provided(name):
            kwargs["name"] = name
        if is_provided(description):
            kwargs["description"] = description
        if is_provided(is_private):
            kwargs["is_private"] = is_private
        if is_provided(default_llm_integration):
            kwargs["default_llm_integration"] = default_llm_integration
        if is_provided(ml_models_enabled):
            kwargs["ml_models_enabled"] = ml_models_enabled
        if is_provided(gradient_start_color):
            kwargs["gradient_start_color"] = gradient_start_color
        if is_provided(gradient_end_color):
            kwargs["gradient_end_color"] = gradient_end_color
        if is_provided(default_agent_runtime):
            kwargs["default_agent_runtime"] = default_agent_runtime

        if not kwargs:
            raise ValueError("At least one field to update must be provided")

        if is_private is True:
            logger.warning(
                "spaces.update: private spaces restrict visibility to space "
                "members and admins. Ensure members are added before the "
                "space becomes inaccessible to other users."
            )

        space_id = _find_space_id(self._api, space)

        from arize._generated import api_client as gen

        body = gen.UpdateSpaceRequest(**kwargs)
        return self._api.update_space(
            space_id=space_id, update_space_request=body
        )

    @prerelease_endpoint(key="spaces.add_user", stage=ReleaseStage.BETA)
    def add_user(
        self,
        *,
        space: str,
        user_id: str,
        role: PredefinedSpaceRole | CustomSpaceRole,
    ) -> SpaceMembership:
        """Add a user to a space (or update their role if already a member).

        If the user is already a member of the space, their role is updated to
        the specified value (upsert). The user must already be a member of the
        space's parent organization — auto-enrollment is not performed.

        **Role constraints**

        - Users with an ``annotator`` account role can only be assigned the
          ``annotator`` predefined space role.
        - Users with a non-annotator account role cannot be assigned the
          ``annotator`` predefined space role.

        Requires space admin role for predefined roles, or ``ROLE_BINDING_CREATE``
        permission for custom roles.

        Args:
            space: Space ID or name.
            user_id: Global ID of the user to add.
            role: Role assignment for the user. Use
                ``PredefinedSpaceRole(name="<role>")`` for predefined roles
                (``ADMIN``, ``MEMBER``, ``READ_ONLY``, ``ANNOTATOR``), or
                ``CustomRoleAssignment(type="CUSTOM", id="<role_id>")`` for a
                custom RBAC role.

        Returns:
            The created or updated space membership record.

        Raises:
            ApiException: If the API request fails
                (for example, space or user not found, user not in the parent
                organization, role constraint violation, or insufficient
                permissions).
        """
        space_id = _find_space_id(self._api, space)

        from arize._generated import api_client as gen

        body = gen.AddSpaceUserRequest(
            user_id=user_id,
            role=gen.SpaceRoleAssignmentRequest(
                gen.PredefinedRoleAssignmentRequest(
                    type=gen.SpaceRoleAssignmentType.PREDEFINED,
                    name=role.name,
                )
                # String literal (not the enum) so mypy narrows the
                # discriminated union; drift is guarded by the test asserting
                # the Literal matches SpaceRoleAssignmentType.
                if role.type == "PREDEFINED"
                else gen.CustomRoleAssignmentRequest(
                    type=gen.SpaceRoleAssignmentType.CUSTOM,
                    id=role.id,
                )
            ),
        )
        return SpaceMembership.model_validate(
            self._api.add_space_user(
                space_id=space_id, add_space_user_request=body
            ),
            from_attributes=True,
        )

    @prerelease_endpoint(key="spaces.list_users", stage=ReleaseStage.ALPHA)
    def list_users(
        self,
        *,
        space: str,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
        user_type: Literal["HUMAN", "BOT"] | None = None,
    ) -> ListSpaceUsersResponse:
        """List users and the roles that grant them access to the space.

        Results are ordered by creation time, oldest first, with user ID as a
        tiebreaker. The opaque pagination cursor tracks both values.

        A page may contain fewer users than the limit even when more pages
        remain. Follow ``pagination.has_more`` and ``pagination.next_cursor``.

        Args:
            space: Space ID or name.
            limit: Maximum number of users to return (1-100).
            cursor: Opaque pagination cursor from a previous response.
            user_type: Optional filter for human users or bots.

        Returns:
            A paginated list of space users.

        Raises:
            ApiException: If the API request fails.
        """
        space_id = _find_space_id(self._api, space)
        return self._api.list_space_users(
            space_id=space_id,
            limit=limit,
            cursor=cursor,
            user_type=UserType(user_type) if user_type is not None else None,
        )

    @prerelease_endpoint(key="spaces.remove_user", stage=ReleaseStage.BETA)
    def remove_user(self, *, space: str, user_id: str) -> None:
        """Remove a user from a space.

        Removes the user's direct role assignments in the space.

        Requires space admin role (legacy auth) or ``ROLE_BINDING_DELETE``
        permission (RBAC).

        Args:
            space: Space ID or name.
            user_id: Global ID of the user to remove.

        Returns:
            This method returns None on success (204 No Content response).

        Raises:
            ApiException: If the API request fails
                (for example, space or user not found, or user is not a member
                of the space).
        """
        space_id = _find_space_id(self._api, space)
        return self._api.remove_space_user(space_id=space_id, user_id=user_id)
