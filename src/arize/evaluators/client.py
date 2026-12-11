"""Client implementation for managing evaluators in the Arize platform."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from arize._generated.api_client.models.evaluator_version_code import (
    EvaluatorVersionCode as _GenEvaluatorVersionCode,
)
from arize._generated.api_client.models.evaluator_version_decision_judge import (
    EvaluatorVersionDecisionJudge as _GenEvaluatorVersionDecisionJudge,
)
from arize._utils import unwrap_oneof
from arize.constants.config import DEFAULT_LIST_LIMIT
from arize.evaluators.types import (
    CodeConfig,
    CodeConfigRequest,
    CreateDecisionJudgeEvaluatorVersionRequest,
    CreateRemoteEvaluatorVersionRequest,
    CustomCodeConfig,
    CustomCodeConfigRequest,
    DecisionJudgeConfig,
    DecisionJudgeConfigInput,
    DecisionJudgeQuestionInput,
    DecisionJudgeQuestionInputVariant,
    DecisionJudgeQuestionVariant,
    DeleteEvaluatorVersionsResponse,
    EvaluatorType,
    EvaluatorVersionCode,
    EvaluatorVersionDecisionJudge,
    EvaluatorVersionRemote,
    EvaluatorWithVersion,
    ListEvaluatorVersionsResponse,
    ManagedCodeConfig,
    ManagedCodeConfigRequest,
    RemoteConfigInput,
    TemplateConfigInput,
)
from arize.pre_releases import ReleaseStage, prerelease_endpoint
from arize.utils.resolve import (
    _find_evaluator_id,
    _find_space_id,
    _resolve_resource,
)
from arize.utils.unset import _UNSET, UNSET, is_provided

if TYPE_CHECKING:
    import builtins

    from arize._generated.api_client.api_client import ApiClient
    from arize.config import SDKConfiguration
    from arize.evaluators.types import (
        Evaluator,
        EvaluatorVersionHarness,
        EvaluatorVersionTemplate,
        ListEvaluatorsResponse,
        ListEvaluatorTemplatesResponse,
    )


logger = logging.getLogger(__name__)


class EvaluatorsClient:
    """Client for managing Arize evaluators and evaluator versions.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.

    The evaluators client is a thin wrapper around the generated REST API client,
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

        self._api = gen.EvaluatorsApi(generated_client)
        self._spaces_api = gen.SpacesApi(generated_client)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_code_config(
        item: CodeConfigRequest
        | CodeConfig
        | CustomCodeConfigRequest
        | ManagedCodeConfigRequest
        | CustomCodeConfig
        | ManagedCodeConfig
        | dict,
    ) -> CodeConfigRequest:
        """Normalize a code config to a properly wrapped ``CodeConfigRequest``.

        Accepts:
        - An already-prepared ``CodeConfigRequest`` oneOf wrapper (returned as-is).
        - A ``ManagedCodeConfigRequest`` or ``CustomCodeConfigRequest`` inner request
          type, which is wrapped in a ``CodeConfigRequest`` automatically.
        - An already-wrapped ``CodeConfig`` or unwrapped ``CustomCodeConfig`` /
          ``ManagedCodeConfig`` response type, which is round-tripped through dict to
          produce a ``CodeConfigRequest``.
        - A plain ``dict`` whose keys match one of the inner schemas; parsed via
          ``CodeConfigRequest.from_dict``.
        """
        if isinstance(item, CodeConfigRequest):
            return item
        if isinstance(item, ManagedCodeConfigRequest):
            return CodeConfigRequest(oneof_schema_1_validator=item)
        if isinstance(item, CustomCodeConfigRequest):
            return CodeConfigRequest(oneof_schema_2_validator=item)
        if isinstance(item, ManagedCodeConfig):
            return CodeConfigRequest(
                oneof_schema_1_validator=ManagedCodeConfigRequest.from_dict(
                    item.to_dict()
                )  # type: ignore[arg-type]
            )
        if isinstance(item, CustomCodeConfig):
            return CodeConfigRequest(
                oneof_schema_2_validator=CustomCodeConfigRequest.from_dict(
                    item.to_dict()
                )  # type: ignore[arg-type]
            )
        if isinstance(item, CodeConfig):
            # Round-trip via dict to produce a CodeConfigRequest.
            inner = item.actual_instance
            return (
                EvaluatorsClient._coerce_code_config(inner)
                if inner is not None
                else CodeConfigRequest.from_dict({})
            )  # type: ignore[arg-type]
        if isinstance(item, dict):
            return CodeConfigRequest.from_dict(item)
        raise TypeError(
            f"code_config must be CodeConfigRequest, ManagedCodeConfigRequest, "
            f"CustomCodeConfigRequest, CodeConfig, CustomCodeConfig, ManagedCodeConfig, "
            f"or dict; got {type(item)!r}"
        )

    @staticmethod
    def _coerce_decision_judge_question(
        item: DecisionJudgeQuestionInputVariant
        | DecisionJudgeQuestionVariant
        | DecisionJudgeQuestionInput
        | dict,
    ) -> DecisionJudgeQuestionInput:
        """Normalize one Decision Judge question to a ``DecisionJudgeQuestionInput``.

        Accepts the oneOf wrapper (returned as-is), a concrete input question
        (``DecisionJudgeBooleanQuestionInput`` / ``DecisionJudgeChoiceQuestionInput``
        / ``DecisionJudgeScoreQuestionInput``, wrapped automatically), a question
        read back from the API (``DecisionJudgeBooleanQuestion`` /
        ``DecisionJudgeChoiceQuestion`` / ``DecisionJudgeScoreQuestion``), or a
        plain ``dict`` whose ``type`` selects the variant.
        """
        if isinstance(item, DecisionJudgeQuestionInput):
            return item
        if isinstance(item, DecisionJudgeQuestionInputVariant):
            return DecisionJudgeQuestionInput(item)
        if isinstance(item, DecisionJudgeQuestionVariant):
            item = item.to_dict()
        if isinstance(item, dict):
            return DecisionJudgeQuestionInput.from_dict(item)
        raise TypeError(
            "each question must be a Decision Judge question input or read "
            "model, a DecisionJudgeQuestionInput, or a dict; "
            f"got {type(item)!r}"
        )

    @classmethod
    def _coerce_decision_judge_config(
        cls, config: DecisionJudgeConfigInput | DecisionJudgeConfig | dict
    ) -> DecisionJudgeConfigInput:
        """Normalize a Decision Judge config to a ``DecisionJudgeConfigInput``.

        Accepts a ``DecisionJudgeConfigInput`` (returned as-is), a
        :class:`DecisionJudgeConfig` read back from the API (its read-only
        ``data_granularity`` is dropped), or a ``dict`` with
        ``ai_integration_id``, ``model_name``, ``state_template``, and
        ``questions``. Questions in a read config or a dict may be any shape
        :meth:`_coerce_decision_judge_question` accepts.
        """
        if isinstance(config, DecisionJudgeConfigInput):
            return config
        if isinstance(config, DecisionJudgeConfig):
            fields: dict[str, Any] = {
                "ai_integration_id": config.ai_integration_id,
                "model_name": config.model_name,
                "state_template": config.state_template,
                "questions": config.questions,
            }
        elif isinstance(config, dict):
            fields = {
                k: v for k, v in config.items() if k != "data_granularity"
            }
        else:
            raise TypeError(
                "decision_judge_config must be a DecisionJudgeConfigInput, "
                f"DecisionJudgeConfig, or dict; got {type(config)!r}"
            )
        fields["questions"] = [
            cls._coerce_decision_judge_question(q)
            for q in fields.get("questions") or []
        ]
        return DecisionJudgeConfigInput(**fields)

    # -------------------------------------------------------------------------
    # Evaluators
    # -------------------------------------------------------------------------

    @prerelease_endpoint(key="evaluators.list", stage=ReleaseStage.BETA)
    def list(
        self,
        *,
        name: str | None = None,
        space: str | None = None,
        evaluator_type: EvaluatorType | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListEvaluatorsResponse:
        """List evaluators the user has access to.

        Results are sorted by update date (most recent first). This endpoint
        supports cursor-based pagination. When ``space`` is provided, results
        are limited to that space; otherwise evaluators from all permitted spaces
        are returned.

        Decision Judge evaluators are returned only when ``evaluator_type`` is
        :attr:`~arize.evaluators.types.EvaluatorType.DECISION_JUDGE`; without
        a filter, evaluators of every other type are returned.

        Args:
            name: Optional case-insensitive substring filter on the evaluator name.
            space: Optional space filter. If the value is a base64-encoded resource ID it is
                treated as a space ID; otherwise it is used as a case-insensitive
                substring filter on the space name.
            evaluator_type: Optional filter to a single evaluator type
                (for example ``EvaluatorType.DECISION_JUDGE``).
            limit: Maximum number of evaluators to return (1-100).
            cursor: Opaque pagination cursor from a previous response.

        Returns:
            A paginated evaluator list response from the Arize REST API.

        Raises:
            ApiException: If the API request fails.
        """
        resolved_space = _resolve_resource(space)
        kwargs: dict[str, Any] = {}
        if evaluator_type is not None:
            kwargs["type"] = evaluator_type
        return self._api.list_evaluators(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=name,
            limit=limit,
            cursor=cursor,
            **kwargs,
        )

    @prerelease_endpoint(
        key="evaluators.list_templates", stage=ReleaseStage.BETA
    )
    def list_templates(self) -> ListEvaluatorTemplatesResponse:
        """List the built-in LLM-as-a-judge evaluator templates.

        The catalog is identical for every caller and is not paginated. Each
        template carries the judge prompt, its labels and scores, optimization
        direction, and data granularity. Map these fields onto the
        ``template_config`` of :meth:`create_template_evaluator` to create an
        evaluator from a template.

        Returns:
            The full list of built-in evaluator templates.

        Raises:
            ApiException: If the API request fails.
        """
        return self._api.list_evaluator_templates()

    @prerelease_endpoint(key="evaluators.get", stage=ReleaseStage.BETA)
    def get(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        version_id: str | None = None,
    ) -> EvaluatorWithVersion:
        """Get an evaluator by name or ID, with its resolved version.

        By default, the latest version is returned. Pass ``version_id`` to
        resolve a specific version instead.

        Args:
            evaluator: Evaluator name or identifier (base64) to retrieve.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            version_id: Optional version identifier (base64). If omitted, the
                latest version is returned.

        Returns:
            The evaluator with its resolved version.

        Raises:
            ApiException: If the API request fails
                (for example, evaluator not found).
        """
        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        result = self._api.get_evaluator(
            evaluator_id=evaluator_id,
            version_id=version_id,
        )
        return EvaluatorWithVersion.model_validate(result, from_attributes=True)

    @prerelease_endpoint(
        key="evaluators.create_template", stage=ReleaseStage.BETA
    )
    def create_template_evaluator(
        self,
        *,
        name: str,
        space: str,
        commit_message: str,
        template_config: TemplateConfigInput,
        description: str | None = None,
    ) -> EvaluatorWithVersion:
        r"""Create a new template evaluator with an initial version.

        The evaluator ``name`` must be unique within the given space.

        Args:
            name: Evaluator name (must be unique within the space).
            space: Space name or ID to create the evaluator in.
            commit_message: Commit message for the initial version.
            template_config: Template configuration for the evaluator.
                Build with :class:`arize.evaluators.types.TemplateConfigInput`.
                Required fields:

                - ``name`` — eval column name; must match
                  ``^[a-zA-Z0-9_\\s\\-&()]+$``.
                - ``template`` — prompt template string with ``{variable}``
                  placeholders referencing span/trace attributes.
                - ``include_explanations`` — whether the LLM should include a
                  reasoning explanation alongside the score.
                - ``use_function_calling`` — prefer structured function-call
                  output over free-text parsing when the model supports it.
                - ``classification_choices`` — required map of choice label to
                  numeric score, e.g. ``{"relevant": 1, "irrelevant": 0}``.
                - ``llm_config`` — :class:`arize.evaluators.types.EvaluatorLlmConfig`
                  specifying the model provider, model name, and API key.

                Optional fields: ``use_structured_output``, ``direction``,
                ``data_granularity``.

            description: Optional human-readable description of the evaluator.

        Returns:
            The created evaluator with its initial version.

        Raises:
            ApiException: If the API request fails
                (for example, name conflict or invalid payload).
        """
        from arize._generated import api_client as gen

        version = gen.CreateEvaluatorVersionRequest(
            gen.CreateTemplateEvaluatorVersionRequest(
                commit_message=commit_message,
                template_config=template_config,
            )
        )
        space_id = _find_space_id(self._spaces_api, space)
        body = gen.CreateEvaluatorRequest(
            name=name,
            space_id=space_id,
            type=gen.EvaluatorType.TEMPLATE,
            description=description,
            version=version,
        )
        result = self._api.create_evaluator(create_evaluator_request=body)
        return EvaluatorWithVersion.model_validate(result, from_attributes=True)

    @prerelease_endpoint(key="evaluators.create_code", stage=ReleaseStage.BETA)
    def create_code_evaluator(
        self,
        *,
        name: str,
        space: str,
        commit_message: str,
        code_config: CodeConfig
        | CustomCodeConfig
        | ManagedCodeConfig
        | CodeConfigRequest
        | CustomCodeConfigRequest
        | ManagedCodeConfigRequest
        | dict,
        description: str | None = None,
    ) -> EvaluatorWithVersion:
        """Create a new code evaluator with an initial version.

        The evaluator ``name`` must be unique within the given space.

        Args:
            name: Evaluator name (must be unique within the space).
            space: Space name or ID to create the evaluator in.
            commit_message: Commit message for the initial version.
            code_config: Code configuration for the evaluator. Accepts a
                :class:`arize.evaluators.types.CodeConfig` wrapper, an unwrapped
                :class:`arize.evaluators.types.ManagedCodeConfig` or
                :class:`arize.evaluators.types.CustomCodeConfig`, or a plain
                ``dict`` matching one of those schemas.
            description: Optional human-readable description of the evaluator.

        Returns:
            The created evaluator with its initial version.

        Raises:
            ApiException: If the API request fails
                (for example, name conflict or invalid payload).
        """
        from arize._generated import api_client as gen

        version = gen.CreateEvaluatorVersionRequest(
            gen.CreateCodeEvaluatorVersionRequest(
                commit_message=commit_message,
                code_config=self._coerce_code_config(code_config),
            )
        )
        space_id = _find_space_id(self._spaces_api, space)
        body = gen.CreateEvaluatorRequest(
            name=name,
            space_id=space_id,
            type=gen.EvaluatorType.CODE,
            description=description,
            version=version,
        )
        result = self._api.create_evaluator(create_evaluator_request=body)
        return EvaluatorWithVersion.model_validate(result, from_attributes=True)

    @prerelease_endpoint(
        key="evaluators.create_remote", stage=ReleaseStage.BETA
    )
    def create_remote_evaluator(
        self,
        *,
        name: str,
        space: str,
        integration_id: str,
        commit_message: str,
        description: str | None = None,
    ) -> EvaluatorWithVersion:
        """Create a new remote evaluator with an initial version.

        Remote evaluators call a customer-hosted HTTP endpoint on each
        evaluation run. The endpoint must already exist as an ``EVALUATOR``
        integration. Create it using ``POST /v2/integrations`` with
        ``type: "EVALUATOR"`` and use the returned integration ID.
        Requires an Enterprise account.

        Args:
            name: Evaluator name (must be unique within the space).
            space: Space name or ID to create the evaluator in.
            integration_id: Global ID of an ``EVALUATOR`` integration that
                defines the remote endpoint, headers, and input schema.
            commit_message: Commit message for the initial version.
            description: Optional human-readable description of the evaluator.

        Returns:
            The created evaluator with its initial version.

        Raises:
            ApiException: If the API request fails (for example, name
                conflict, invalid payload, or feature flag disabled).
        """
        from arize._generated import api_client as gen

        remote_config = RemoteConfigInput(integration_id=integration_id)
        version = gen.CreateEvaluatorVersionRequest(
            CreateRemoteEvaluatorVersionRequest(
                commit_message=commit_message,
                remote_config=remote_config,
            )
        )
        space_id = _find_space_id(self._spaces_api, space)
        body = gen.CreateEvaluatorRequest(
            name=name,
            space_id=space_id,
            type=gen.EvaluatorType.REMOTE,
            description=description,
            version=version,
        )
        result = self._api.create_evaluator(create_evaluator_request=body)
        return EvaluatorWithVersion.model_validate(result, from_attributes=True)

    @prerelease_endpoint(
        key="evaluators.create_decision_judge", stage=ReleaseStage.BETA
    )
    def create_decision_judge_evaluator(
        self,
        *,
        name: str,
        space: str,
        commit_message: str,
        decision_judge_config: DecisionJudgeConfigInput
        | DecisionJudgeConfig
        | dict,
        description: str | None = None,
    ) -> EvaluatorWithVersion:
        """Create a new Decision Judge evaluator with an initial version.

        A Decision Judge evaluator asks a set of typed questions about each
        span and writes one result per question. It runs on spans only.
        Decision Judge must be enabled for the account; otherwise the API
        returns ``403``.

        Args:
            name: Evaluator name (must be unique within the space).
            space: Space name or ID to create the evaluator in.
            commit_message: Commit message for the initial version.
            decision_judge_config: The Decision Judge configuration. Pass a
                :class:`~arize.evaluators.types.DecisionJudgeConfigInput`
                (questions wrapped in ``DecisionJudgeQuestionInput``), a
                :class:`~arize.evaluators.types.DecisionJudgeConfig` read back
                from an existing version, or a ``dict`` with these keys:

                - ``ai_integration_id`` — ID of the AI integration that runs
                  the evaluator. Its provider must support Decision Judge, and
                  it must be available in the space.
                - ``model_name`` — a Decision Judge model of the integration's
                  provider (for example ``gpt-6-luna`` for OpenAI).
                - ``state_template`` — the state sent to the model, with
                  ``{variable}`` placeholders filled from span attributes.
                - ``questions`` — 1 to 64 questions. Each is a
                  ``DecisionJudgeBooleanQuestionInput``,
                  ``DecisionJudgeChoiceQuestionInput``,
                  ``DecisionJudgeScoreQuestionInput``, a question read back
                  from the API, or a ``dict`` whose ``type`` selects the shape
                  of ``criteria``: ``BOOLEAN`` takes optional ``true_means``
                  and ``false_means``; ``CHOICE`` takes ``options``, 2 to 255
                  labels mapped to when each applies; ``SCORE`` takes
                  ``levels``, 2 to 10 descriptions from lowest to highest,
                  plus an optional ``direction`` (defaults to ``MAXIMIZE``).

                Question names must be unique within the evaluator
                (case-insensitive). Each question writes its own result,
                named ``eval.<evaluator name> <question name>.label`` and
                ``.score``.
            description: Optional human-readable description of the evaluator.

        Returns:
            The created evaluator with its initial version.

        Raises:
            TypeError: If the config or a question has an unsupported type.
            ValueError: If the config or a question does not match its shape.
            ApiException: If the API request fails (for example, name
                conflict, invalid payload, or Decision Judge not enabled).
        """
        from arize._generated import api_client as gen

        version = gen.CreateEvaluatorVersionRequest(
            CreateDecisionJudgeEvaluatorVersionRequest(
                commit_message=commit_message,
                decision_judge_config=self._coerce_decision_judge_config(
                    decision_judge_config
                ),
            )
        )
        space_id = _find_space_id(self._spaces_api, space)
        body = gen.CreateEvaluatorRequest(
            name=name,
            space_id=space_id,
            type=gen.EvaluatorType.DECISION_JUDGE,
            description=description,
            version=version,
        )
        result = self._api.create_evaluator(create_evaluator_request=body)
        return EvaluatorWithVersion.model_validate(result, from_attributes=True)

    @prerelease_endpoint(key="evaluators.update", stage=ReleaseStage.BETA)
    def update(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        name: str | UNSET | None = _UNSET,
        description: str | UNSET | None = _UNSET,
    ) -> Evaluator:
        """Update an evaluator's metadata.

        Args:
            evaluator: Evaluator name or identifier (base64) to update.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            name: New evaluator name (must be unique within its space). Omit it
                or pass ``None`` to leave the existing name unchanged.
            description: New description for the evaluator. Omit to leave
                unchanged; pass ``None`` to clear it.

        Returns:
            The updated evaluator.

        Raises:
            ApiException: If the API request fails.
        """
        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )

        from arize._generated import api_client as gen

        kwargs: dict[str, Any] = {}
        if is_provided(name) and name is not None:
            kwargs["name"] = name
        if is_provided(description):
            kwargs["description"] = description
        body = gen.UpdateEvaluatorRequest(**kwargs)
        return self._api.update_evaluator(
            evaluator_id=evaluator_id,
            update_evaluator_request=body,
        )

    @prerelease_endpoint(key="evaluators.delete", stage=ReleaseStage.BETA)
    def delete(self, *, evaluator: str, space: str | None = None) -> None:
        """Delete an evaluator and all its versions.

        This operation is irreversible.

        Args:
            evaluator: Evaluator name or identifier (base64) to delete.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.

        Returns:
            None.

        Raises:
            ApiException: If the API request fails
                (for example, evaluator not found).
        """
        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        self._api.delete_evaluator(evaluator_id=evaluator_id)

    # -------------------------------------------------------------------------
    # Evaluator versions
    # -------------------------------------------------------------------------

    @prerelease_endpoint(
        key="evaluators.list_versions", stage=ReleaseStage.BETA
    )
    def list_versions(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListEvaluatorVersionsResponse:
        """List all versions of an evaluator.

        Results are returned with cursor-based pagination.

        Args:
            evaluator: Evaluator name or identifier (base64) to list versions for.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            limit: Maximum number of versions to return (1-100).
            cursor: Opaque pagination cursor from a previous response.

        Returns:
            A paginated evaluator version list response.

        Raises:
            ApiException: If the API request fails.
        """
        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        result = self._api.list_evaluator_versions(
            evaluator_id=evaluator_id,
            limit=limit,
            cursor=cursor,
        )
        return ListEvaluatorVersionsResponse.model_validate(
            result, from_attributes=True
        )

    @prerelease_endpoint(
        key="evaluators.delete_versions", stage=ReleaseStage.BETA
    )
    def delete_versions(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        version_ids: builtins.list[str],
    ) -> DeleteEvaluatorVersionsResponse:
        """Delete a batch of evaluator versions.

        This operation is irreversible. The delete is partial-tolerant: versions
        that exist and belong to the evaluator are deleted; requested IDs that
        were not deleted appear in ``not_deleted_version_ids``. The API still
        returns HTTP 200.

        ``version_ids`` must contain 1-100 IDs. Duplicates are accepted and
        silently collapsed server-side.

        On success, ``completed`` is always true; it does NOT mean every ID was
        deleted. Each requested ID appears in exactly one of
        ``deleted_version_ids`` or ``not_deleted_version_ids``.

        Deleting a version pinned to a running online task un-pins that task
        (falls back to latest).

        Args:
            evaluator: Evaluator name or identifier (base64) to delete versions
                from.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            version_ids: Version identifiers (base64) to delete (1-100).

        Returns:
            A :class:`DeleteEvaluatorVersionsResponse` with ``completed``,
            ``deleted_version_ids``, and ``not_deleted_version_ids``.

        Raises:
            ApiException: If the API request fails.
        """
        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        from arize._generated import api_client as gen

        body = gen.DeleteEvaluatorVersionsRequest(version_ids=version_ids)
        return self._api.delete_evaluator_versions(
            evaluator_id=evaluator_id,
            delete_evaluator_versions_request=body,
        )

    @prerelease_endpoint(key="evaluators.get_version", stage=ReleaseStage.BETA)
    def get_version(
        self, *, version_id: str
    ) -> (
        EvaluatorVersionCode
        | EvaluatorVersionTemplate
        | EvaluatorVersionHarness
        | EvaluatorVersionRemote
        | EvaluatorVersionDecisionJudge
    ):
        """Get a specific evaluator version by its global ID.

        Args:
            version_id: Evaluator version identifier (base64).

        Returns:
            The evaluator version — a :class:`EvaluatorVersionCode` for code
            evaluators (with ``code_config`` already unwrapped), an
            :class:`EvaluatorVersionTemplate` for template evaluators, or an
            :class:`EvaluatorVersionHarness` / :class:`EvaluatorVersionRemote`
            for harness and remote evaluators. Remote evaluators include
            ``remote_config`` with the referenced integration ID. Decision
            Judge evaluators return an :class:`EvaluatorVersionDecisionJudge`
            with its questions unwrapped to their concrete types.

        Raises:
            ApiException: If the API request fails
                (for example, version not found).
        """
        result = self._api.get_evaluator_version(version_id=version_id)
        v = unwrap_oneof(result)
        if isinstance(v, _GenEvaluatorVersionCode):
            return EvaluatorVersionCode.model_validate(v, from_attributes=True)
        if isinstance(v, _GenEvaluatorVersionDecisionJudge):
            return EvaluatorVersionDecisionJudge.model_validate(
                v, from_attributes=True
            )
        return v  # type: ignore[return-value]

    @prerelease_endpoint(
        key="evaluators.create_template_version", stage=ReleaseStage.BETA
    )
    def create_template_version(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        commit_message: str,
        template_config: TemplateConfigInput,
    ) -> EvaluatorVersionTemplate:
        r"""Create a new template version of an existing evaluator.

        The new version becomes the latest version immediately (versioning is
        append-only). Versions are immutable once created; to change the
        configuration, create a new version.

        Args:
            evaluator: Evaluator name or identifier (base64) to add a version to.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            commit_message: Commit message describing the changes in this version.
            template_config: Updated template configuration for this version.
                Build with :class:`arize.evaluators.types.TemplateConfigInput`.
                ``classification_choices`` is required.

        Returns:
            The newly created evaluator version.

        Raises:
            ApiException: If the API request fails.
        """
        from arize._generated import api_client as gen

        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        body = gen.CreateEvaluatorVersionRequest(
            gen.CreateTemplateEvaluatorVersionRequest(
                commit_message=commit_message,
                template_config=template_config,
            )
        )
        result = self._api.create_evaluator_version(
            evaluator_id=evaluator_id,
            create_evaluator_version_request=body,
        )
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(
        key="evaluators.create_code_version", stage=ReleaseStage.BETA
    )
    def create_code_version(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        commit_message: str,
        code_config: CodeConfig
        | CustomCodeConfig
        | ManagedCodeConfig
        | CodeConfigRequest
        | CustomCodeConfigRequest
        | ManagedCodeConfigRequest
        | dict,
    ) -> EvaluatorVersionCode:
        """Create a new code version of an existing evaluator.

        The new version becomes the latest version immediately (versioning is
        append-only). Versions are immutable once created; to change the
        configuration, create a new version.

        Args:
            evaluator: Evaluator name or identifier (base64) to add a version to.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            commit_message: Commit message describing the changes in this version.
            code_config: Updated code configuration for this version. Accepts a
                :class:`arize.evaluators.types.CodeConfig` wrapper, an unwrapped
                :class:`arize.evaluators.types.ManagedCodeConfig` or
                :class:`arize.evaluators.types.CustomCodeConfig`, or a plain
                ``dict`` matching one of those schemas.

        Returns:
            The newly created evaluator version.

        Raises:
            ApiException: If the API request fails.
        """
        from arize._generated import api_client as gen

        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        body = gen.CreateEvaluatorVersionRequest(
            gen.CreateCodeEvaluatorVersionRequest(
                commit_message=commit_message,
                code_config=self._coerce_code_config(code_config),
            )
        )
        result = self._api.create_evaluator_version(
            evaluator_id=evaluator_id,
            create_evaluator_version_request=body,
        )
        return EvaluatorVersionCode.model_validate(
            unwrap_oneof(result), from_attributes=True
        )

    @prerelease_endpoint(
        key="evaluators.create_remote_version", stage=ReleaseStage.BETA
    )
    def create_remote_version(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        integration_id: str,
        commit_message: str,
    ) -> EvaluatorVersionRemote:
        """Create a new remote version of an existing evaluator.

        The new version becomes the latest version immediately (versioning is
        append-only). Versions are immutable once created; to change the
        configuration, create a new version.

        Requires an Enterprise account and an ``EVALUATOR`` integration.

        Args:
            evaluator: Evaluator name or identifier (base64) to add a version
                to.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            integration_id: Global ID of an ``EVALUATOR`` integration that
                defines the remote endpoint, headers, and input schema.
            commit_message: Commit message describing the changes in this
                version.

        Returns:
            The newly created remote evaluator version.

        Raises:
            ApiException: If the API request fails (for example, feature flag
                disabled, integration not found, or wrong integration type).
        """
        from arize._generated import api_client as gen

        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
        )
        remote_config = RemoteConfigInput(integration_id=integration_id)
        body = gen.CreateEvaluatorVersionRequest(
            CreateRemoteEvaluatorVersionRequest(
                commit_message=commit_message,
                remote_config=remote_config,
            )
        )
        result = self._api.create_evaluator_version(
            evaluator_id=evaluator_id,
            create_evaluator_version_request=body,
        )
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(
        key="evaluators.create_decision_judge_version", stage=ReleaseStage.BETA
    )
    def create_decision_judge_version(
        self,
        *,
        evaluator: str,
        space: str | None = None,
        commit_message: str,
        decision_judge_config: DecisionJudgeConfigInput
        | DecisionJudgeConfig
        | dict,
    ) -> EvaluatorVersionDecisionJudge:
        """Create a new Decision Judge version of an existing evaluator.

        The new version becomes the latest version immediately (versioning is
        append-only). It replaces the whole configuration, including every
        question, so pass all the questions the version should ask.
        Decision Judge must be enabled for the account.

        Args:
            evaluator: Evaluator name or identifier (base64) to add a version
                to.
            space: Optional space name or ID. Required when ``evaluator`` is a
                name rather than an ID.
            commit_message: Commit message describing the changes in this
                version.
            decision_judge_config: The Decision Judge configuration. Pass a
                :class:`~arize.evaluators.types.DecisionJudgeConfigInput`
                (questions wrapped in ``DecisionJudgeQuestionInput``), a
                :class:`~arize.evaluators.types.DecisionJudgeConfig` read back
                from an existing version, or a ``dict`` with these keys:

                - ``ai_integration_id`` — ID of the AI integration that runs
                  the evaluator. Its provider must support Decision Judge, and
                  it must be available in the space.
                - ``model_name`` — a Decision Judge model of the integration's
                  provider (for example ``gpt-6-luna`` for OpenAI).
                - ``state_template`` — the state sent to the model, with
                  ``{variable}`` placeholders filled from span attributes.
                - ``questions`` — 1 to 64 questions. Each is a
                  ``DecisionJudgeBooleanQuestionInput``,
                  ``DecisionJudgeChoiceQuestionInput``,
                  ``DecisionJudgeScoreQuestionInput``, a question read back
                  from the API, or a ``dict`` whose ``type`` selects the shape
                  of ``criteria``: ``BOOLEAN`` takes optional ``true_means``
                  and ``false_means``; ``CHOICE`` takes ``options``, 2 to 255
                  labels mapped to when each applies; ``SCORE`` takes
                  ``levels``, 2 to 10 descriptions from lowest to highest,
                  plus an optional ``direction`` (defaults to ``MAXIMIZE``).

                Question names must be unique within the evaluator
                (case-insensitive). Each question writes its own result,
                named ``eval.<evaluator name> <question name>.label`` and
                ``.score``.

        Returns:
            The newly created Decision Judge evaluator version, with its
            questions unwrapped to their concrete types.

        Raises:
            TypeError: If the config or a question has an unsupported type.
            ValueError: If the config or a question does not match its shape.
            ApiException: If the API request fails (for example, the
                evaluator is not a Decision Judge evaluator, or Decision Judge
                is not enabled).
        """
        from arize._generated import api_client as gen

        evaluator_id = _find_evaluator_id(
            api=self._api,
            spaces_api=self._spaces_api,
            evaluator=evaluator,
            space=space,
            evaluator_type=EvaluatorType.DECISION_JUDGE,
        )
        body = gen.CreateEvaluatorVersionRequest(
            CreateDecisionJudgeEvaluatorVersionRequest(
                commit_message=commit_message,
                decision_judge_config=self._coerce_decision_judge_config(
                    decision_judge_config
                ),
            )
        )
        result = self._api.create_evaluator_version(
            evaluator_id=evaluator_id,
            create_evaluator_version_request=body,
        )
        return EvaluatorVersionDecisionJudge.model_validate(
            unwrap_oneof(result), from_attributes=True
        )
