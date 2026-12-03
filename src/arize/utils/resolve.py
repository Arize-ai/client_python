"""Utilities for resolving resource identifiers (ID or name) to IDs."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from arize._generated.api_client.exceptions import ApiException
from arize._generated.api_client.models.ai_integration_provider import (
    AiIntegrationProvider,
)
from arize._generated.api_client.models.evaluator_type import EvaluatorType
from arize._generated.api_client.models.llm_integration_provider import (
    LlmIntegrationProvider,
)
from arize._generated.api_client.models.task_type import TaskType
from arize.exceptions.spaces import AmbiguousNameError
from arize.utils.response import require_operation_value

if TYPE_CHECKING:
    from arize._generated.api_client import (
        AIIntegrationsApi,
        AnnotationConfigsApi,
        AnnotationQueuesApi,
        DatasetsApi,
        EvaluatorsApi,
        ExperimentsApi,
        IntegrationsApi,
        OrganizationsApi,
        ProjectsApi,
        PromptsApi,
        RolesApi,
        SpacesApi,
        TasksApi,
        UsersApi,
        WebhooksApi,
    )
    from arize._generated.api_client.models.integration_type import (
        IntegrationType,
    )


class _Pagination(Protocol):
    @property
    def next_cursor(self) -> str | None: ...


class _PaginatedResponse(Protocol):
    @property
    def pagination(self) -> _Pagination | None: ...


def _next_cursor(response: _PaginatedResponse, *, field: str) -> str | None:
    pagination = require_operation_value(response.pagination, field=field)
    return pagination.next_cursor


logger = logging.getLogger(__name__)

_LIST_PAGE_SIZE = 100

# Lists leave these providers out unless a provider filter names them, so a
# name lookup that misses the default list retries once per provider.
_DECISION_JUDGE_ONLY_PROVIDERS = ("TYPE_SAFE_AI", "PERPLEXITY", "CLOUDFLARE")


def _is_unsupported_filter(exc: ApiException) -> bool:
    """Whether a fallback list call failed because the server rejects the filter.

    Servers that predate an opt-in ``type`` or ``provider`` value answer 400 or
    422 instead of an empty page, which for a name lookup means not found.
    """
    return exc.status in (400, 422)


class NotFoundError(Exception):
    """Raised when a resource cannot be found by the given ID or name."""

    def __init__(  # noqa:D107
        self,
        resource_type: str,
        name: str,
        available_names: list[str] | None = None,
        hint: str | None = None,
    ) -> None:
        available = ""
        if available_names:
            available = (
                f" Available {resource_type}s: {', '.join(available_names)}"
            )
        hint_text = f" {hint}" if hint else ""
        super().__init__(
            f"{resource_type} '{name}' not found.{available}{hint_text}"
        )
        self.resource_type = resource_type
        self.resource_name = name
        self.available_names = available_names or []


@dataclass
class ResolvedIdentifier:
    """Holds either a resource ID or a resource name (not both)."""

    id: str | None = None
    name: str | None = None

    def is_id(self) -> bool:
        """Return True if this holds an ID."""
        return self.id is not None

    def is_name(self) -> bool:
        """Return True if this holds a name."""
        return self.name is not None

    def is_set(self) -> bool:
        """Return True if this holds either an ID or a name."""
        return self.is_id() or self.is_name()


def is_resource_id(value: str) -> bool:
    """Return True if *value* looks like a base64-encoded resource ID.

    Base64 IDs decode to a string containing a colon, e.g. ``"Space:1:bFuL"``.
    """
    try:
        decoded = base64.b64decode(value, validate=True).decode("utf-8")
    except Exception:
        return False
    return ":" in decoded


def _resolve_resource(value: str | None) -> ResolvedIdentifier:
    """Split a name-or-ID string into a :class:`ResolvedIdentifier`.

    - ``None`` → both fields ``None``
    - base64-encoded identifier → ``id`` field set
    - any other string → ``name`` field set

    Args:
        value: A resource ID, resource name, or *None*.

    Returns:
        A :class:`ResolvedIdentifier` instance.
    """
    if value is None:
        return ResolvedIdentifier()
    if is_resource_id(value):
        return ResolvedIdentifier(id=value)
    return ResolvedIdentifier(name=value)


def _find_space_id(api: SpacesApi, space: str) -> str:
    """Resolve a space ID or name to a space ID.

    If *space* is a base64-encoded identifier it is returned as-is. Otherwise,
    the list spaces endpoint is called to find an exact name match.

    Args:
        api: SpacesApi instance.
        space: Space ID or name.

    Returns:
        The resolved space ID.

    Raises:
        NotFoundError: If the space name cannot be found.
        AmbiguousNameError: If multiple spaces share the same name (e.g.
            across different organizations). Pass a space ID instead.
    """
    if is_resource_id(space):
        return space

    matches: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_spaces(
            name=space,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        matches.extend(
            require_operation_value(s.id, field="space.id")
            for s in require_operation_value(
                response.spaces, field="response.spaces"
            )
            if s.name == space
        )
        cursor = _next_cursor(response, field="space_list.pagination")
        if not cursor:
            break

    if len(matches) > 1:
        raise AmbiguousNameError("space", space, matches)
    if matches:
        logger.debug("Resolved space '%s' → %s", space, matches[0])
        return matches[0]

    raise NotFoundError("space", space)


def _find_project_id(
    api: ProjectsApi,
    spaces_api: SpacesApi,
    project: str,
    space: str | None,
) -> str:
    """Resolve a project ID or name to a project ID.

    Args:
        api: ProjectsApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        project: Project ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved project ID.

    Raises:
        NotFoundError: If the project name cannot be found or *space* is not
            provided when needed.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(project):
        return project

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "project",
            project,
            hint=(
                "Provide 'space' so the project name can be resolved, "
                "or provide the project ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_projects(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=project,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for p in require_operation_value(
            response.projects, field="response.projects"
        ):
            if p.name == project:
                logger.debug("Resolved project '%s' → %s", project, p.id)
                return require_operation_value(p.id, field="project.id")
            if p.name is not None:
                available.append(p.name)
        cursor = _next_cursor(response, field="project_list.pagination")
        if not cursor:
            break

    raise NotFoundError("project", project, available)


def _find_dataset_id(
    api: DatasetsApi,
    spaces_api: SpacesApi,
    dataset: str,
    space: str | None,
) -> str:
    """Resolve a dataset ID or name to a dataset ID.

    Args:
        api: DatasetsApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        dataset: Dataset ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved dataset ID.

    Raises:
        NotFoundError: If the dataset name cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(dataset):
        return dataset

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "dataset",
            dataset,
            hint=(
                "Provide 'space' so the dataset name can be resolved, "
                "or provide the dataset ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_datasets(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=dataset,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for d in require_operation_value(
            response.datasets, field="response.datasets"
        ):
            if d.name == dataset:
                logger.debug("Resolved dataset '%s' → %s", dataset, d.id)
                return require_operation_value(d.id, field="dataset.id")
            if d.name is not None:
                available.append(d.name)
        cursor = _next_cursor(response, field="dataset_list.pagination")
        if not cursor:
            break

    raise NotFoundError("dataset", dataset, available)


def _find_experiment_id(
    api: ExperimentsApi,
    datasets_api: DatasetsApi,
    spaces_api: SpacesApi,
    experiment: str,
    dataset: str | None,
    space: str | None,
) -> str:
    """Resolve an experiment ID or name to an experiment ID.

    Args:
        api: ExperimentsApi instance.
        datasets_api: DatasetsApi instance, used to resolve a dataset name to an ID.
        spaces_api: SpacesApi instance, used to resolve a space name to an ID
            when resolving a standalone experiment by name.
        experiment: Experiment ID or name.
        dataset: Dataset ID or name. Provide this to resolve a
            dataset-associated experiment by name.
        space: Space ID or name. When *dataset* is a name, used to resolve
            it. When *dataset* is not provided, used to resolve a standalone
            experiment by name directly within that space.

    Returns:
        The resolved experiment ID.

    Raises:
        NotFoundError: If the experiment name cannot be found.
        AmbiguousNameError: If *dataset* is not provided and *experiment*
            matches both a standalone experiment and a dataset-associated
            experiment in *space* (their names are only guaranteed unique
            within each of those two scopes separately, not jointly). Pass
            the experiment ID, or *dataset* to select the dataset-associated
            one, to disambiguate.
    """
    if is_resource_id(experiment):
        return experiment

    resolved_dataset = _resolve_resource(dataset)
    resolved_space = _resolve_resource(space)

    if not resolved_dataset.is_set() and not resolved_space.is_set():
        raise NotFoundError(
            "experiment",
            experiment,
            hint=(
                "Provide 'dataset' (to resolve a dataset-associated "
                "experiment) or 'space' (to resolve a standalone experiment) "
                "so the experiment name can be resolved, or provide the "
                "experiment ID instead of the name."
            ),
        )

    dataset_id: str | None = None
    space_id: str | None = None
    if resolved_dataset.is_set():
        if resolved_dataset.is_name() and not resolved_space.is_set():
            raise NotFoundError(
                "experiment",
                experiment,
                hint=(
                    "Provide 'space' so the dataset name can be resolved, "
                    "which is needed to resolve the experiment name. Alternatively, "
                    "you can provide the experiment ID, or the dataset ID instead of the name."
                ),
            )
        dataset_id = (
            resolved_dataset.id
            if resolved_dataset.is_id()
            else _find_dataset_id(
                datasets_api,
                spaces_api,
                resolved_dataset.name,  # type:ignore[arg-type]
                space,
            )
        )
    else:
        # No dataset: resolve a standalone experiment within the space.
        space_id = (
            resolved_space.id
            if resolved_space.is_id()
            else _find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []
    # Only populated when space_id is used (dataset_id is None): unlike a
    # dataset-scoped search, a space's experiment list mixes standalone and
    # dataset-associated experiments, so a name collision across the two is
    # possible. Collect every match before deciding, rather than returning the
    # first one, so a collision raises instead of silently returning the
    # wrong experiment.
    space_scoped_matches: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_experiments(
            dataset_id=dataset_id,
            space_id=space_id,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for e in require_operation_value(
            response.experiments, field="response.experiments"
        ):
            if e.name != experiment:
                if e.name is not None:
                    available.append(e.name)
                continue
            if dataset_id is not None:
                # Dataset-scoped: name is unique per dataset, so
                # the first match is the only possible match.
                logger.debug("Resolved experiment '%s' → %s", experiment, e.id)
                return require_operation_value(e.id, field="experiment.id")
            space_scoped_matches.append(
                require_operation_value(e.id, field="experiment.id")
            )
        cursor = _next_cursor(response, field="experiment_list.pagination")
        if not cursor:
            break

    if len(space_scoped_matches) > 1:
        raise AmbiguousNameError("experiment", experiment, space_scoped_matches)
    if space_scoped_matches:
        logger.debug(
            "Resolved experiment '%s' → %s", experiment, space_scoped_matches[0]
        )
        return space_scoped_matches[0]

    raise NotFoundError("experiment", experiment, available)


def _find_prompt_id(
    api: PromptsApi,
    spaces_api: SpacesApi,
    prompt: str,
    space: str | None,
) -> str:
    """Resolve a prompt ID or name to a prompt ID.

    Args:
        api: PromptsApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        prompt: Prompt ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved prompt ID.

    Raises:
        NotFoundError: If the prompt name cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(prompt):
        return prompt

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "prompt",
            prompt,
            hint=(
                "Provide 'space' so the prompt name can be resolved, "
                "or provide the prompt ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_prompts(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=prompt,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for p in require_operation_value(
            response.prompts, field="response.prompts"
        ):
            if p.name == prompt:
                logger.debug("Resolved prompt '%s' → %s", prompt, p.id)
                return require_operation_value(p.id, field="prompt.id")
            if p.name is not None:
                available.append(p.name)
        cursor = _next_cursor(response, field="prompt_list.pagination")
        if not cursor:
            break

    raise NotFoundError("prompt", prompt, available)


def _find_evaluator_id(
    api: EvaluatorsApi,
    spaces_api: SpacesApi,
    evaluator: str,
    space: str | None,
    evaluator_type: EvaluatorType | None = None,
) -> str:
    """Resolve an evaluator ID or name to an evaluator ID.

    The default evaluator list leaves out Decision Judge evaluators, so when
    *evaluator_type* is omitted and the name is not found, the lookup is
    repeated for Decision Judge evaluators.

    Args:
        api: EvaluatorsApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        evaluator: Evaluator ID or name.
        space: Space ID or name used to filter the lookup.
        evaluator_type: Optional evaluator type to scope the lookup to.

    Returns:
        The resolved evaluator ID.

    Raises:
        NotFoundError: If the evaluator name cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(evaluator):
        return evaluator

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "evaluator",
            evaluator,
            hint=(
                "Provide 'space' so the evaluator name can be resolved, "
                "or provide the evaluator ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    filters: list[dict[str, Any]] = (
        [{"type": evaluator_type}]
        if evaluator_type is not None
        else [{}, {"type": EvaluatorType.DECISION_JUDGE}]
    )
    available: list[str] = []

    for index, extra in enumerate(filters):
        cursor: str | None = None
        while True:
            try:
                response = api.list_evaluators(
                    space_id=resolved_space.id,
                    space_name=resolved_space.name,
                    name=evaluator,
                    limit=_LIST_PAGE_SIZE,
                    cursor=cursor,
                    **extra,
                )
            except ApiException as exc:
                if index > 0 and _is_unsupported_filter(exc):
                    break
                raise
            for ev in require_operation_value(
                response.evaluators, field="response.evaluators"
            ):
                if ev.name == evaluator:
                    logger.debug(
                        "Resolved evaluator '%s' → %s", evaluator, ev.id
                    )
                    return require_operation_value(ev.id, field="evaluator.id")
                if ev.name is not None and ev.name not in available:
                    available.append(ev.name)
            cursor = _next_cursor(response, field="evaluator_list.pagination")
            if not cursor:
                break

    raise NotFoundError("evaluator", evaluator, available)


def _find_annotation_config_id(
    api: AnnotationConfigsApi,
    spaces_api: SpacesApi,
    annotation_config: str,
    space: str | None,
) -> str:
    """Resolve an annotation config ID or name to an annotation config ID.

    Args:
        api: AnnotationConfigsApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        annotation_config: Annotation config ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved annotation config ID.

    Raises:
        NotFoundError: If the annotation config name cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(annotation_config):
        return annotation_config

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "annotation config",
            annotation_config,
            hint=(
                "Provide 'space' so the annotation config name can be resolved, "
                "or provide the annotation config ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_annotation_configs(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=annotation_config,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for ac in require_operation_value(
            response.annotation_configs, field="response.annotation_configs"
        ):
            inner = ac.actual_instance
            if inner is None:
                continue
            if inner.name == annotation_config:
                logger.debug(
                    "Resolved annotation config '%s' → %s",
                    annotation_config,
                    inner.id,
                )
                return require_operation_value(
                    inner.id, field="annotation_config.id"
                )
            if inner.name is not None:
                available.append(inner.name)
        cursor = _next_cursor(
            response, field="annotation_config_list.pagination"
        )
        if not cursor:
            break

    raise NotFoundError("annotation config", annotation_config, available)


def _find_ai_integration_id(
    api: AIIntegrationsApi,
    spaces_api: SpacesApi,
    integration: str,
    space: str | None,
) -> str:
    """Resolve an AI integration ID or name to an AI integration ID.

    Args:
        api: AIIntegrationsApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        integration: AI integration ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved AI integration ID.

    Raises:
        NotFoundError: If the AI integration name cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(integration):
        return integration

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "AI integration",
            integration,
            hint=(
                "Provide 'space' so the AI integration name can be resolved, "
                "or provide the AI integration ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    filters: list[dict[str, Any]] = [
        {},
        *(
            {"provider": AiIntegrationProvider(p)}
            for p in _DECISION_JUDGE_ONLY_PROVIDERS
        ),
    ]
    available: list[str] = []

    for index, extra in enumerate(filters):
        cursor: str | None = None
        while True:
            try:
                response = api.list_ai_integrations(
                    space_id=resolved_space.id,
                    space_name=resolved_space.name,
                    name=integration,
                    limit=_LIST_PAGE_SIZE,
                    cursor=cursor,
                    **extra,
                )
            except ApiException as exc:
                if index > 0 and _is_unsupported_filter(exc):
                    break
                raise
            for ai in require_operation_value(
                response.ai_integrations, field="response.ai_integrations"
            ):
                if ai.name == integration:
                    logger.debug(
                        "Resolved AI integration '%s' → %s", integration, ai.id
                    )
                    return require_operation_value(
                        ai.id, field="ai_integration.id"
                    )
                if ai.name is not None and ai.name not in available:
                    available.append(ai.name)
            cursor = _next_cursor(
                response, field="ai_integration_list.pagination"
            )
            if not cursor:
                break

    raise NotFoundError("AI integration", integration, available)


def _find_integration_id(
    api: IntegrationsApi,
    integration: str,
    integration_type: IntegrationType | None,
    space: str | None,
) -> str:
    """Resolve an integration ID or name to an integration ID.

    Integrations are polymorphic (LLM and agent) and owned at the account level:
    a name is unique per ``(account, type)``, so ``integration_type`` alone is
    sufficient to resolve a name to an ID — but it is required, since the same
    name may exist for each type. IDs resolve without a type. ``space`` is an
    optional visibility filter, not required for disambiguation.

    Args:
        api: IntegrationsApi instance.
        integration: Integration ID or name.
        integration_type: The integration type used to scope the name lookup.
            Required when *integration* is a name; ignored for IDs.
        space: Optional space ID or name used to filter the lookup by visibility.

    Returns:
        The resolved integration ID.

    Raises:
        NotFoundError: If the integration name cannot be found, or if
            *integration* is a name and *integration_type* is not provided.
    """
    if is_resource_id(integration):
        return integration

    if integration_type is None:
        raise NotFoundError(
            "integration",
            integration,
            hint=(
                "Provide 'integration_type' so the integration name can be "
                "resolved, or provide the integration ID instead of the name."
            ),
        )

    resolved_space = _resolve_resource(space)

    filters: list[dict[str, Any]] = [{}]
    if integration_type == "LLM":
        filters.extend(
            {"provider": LlmIntegrationProvider(p)}
            for p in (*_DECISION_JUDGE_ONLY_PROVIDERS, "AZURE_OPEN_AI")
        )
    available: list[str] = []

    for index, extra in enumerate(filters):
        cursor: str | None = None
        while True:
            try:
                response = api.list_integrations(
                    type=integration_type,
                    space_id=resolved_space.id,
                    space_name=resolved_space.name,
                    name=integration,
                    limit=_LIST_PAGE_SIZE,
                    cursor=cursor,
                    **extra,
                )
            except ApiException as exc:
                if index > 0 and _is_unsupported_filter(exc):
                    break
                raise
            for item in require_operation_value(
                response.integrations, field="response.integrations"
            ):
                inner = item.actual_instance
                if inner is None:
                    continue
                if inner.name == integration:
                    logger.debug(
                        "Resolved integration '%s' → %s", integration, inner.id
                    )
                    return require_operation_value(
                        inner.id, field="integration.id"
                    )
                if inner.name is not None and inner.name not in available:
                    available.append(inner.name)
            cursor = _next_cursor(response, field="integration_list.pagination")
            if not cursor:
                break

    raise NotFoundError("integration", integration, available)


def _find_annotation_queue_id(
    api: AnnotationQueuesApi,
    spaces_api: SpacesApi,
    annotation_queue: str,
    space: str | None,
) -> str:
    """Resolve an annotation queue by ID or name and return its unique ID.

    Args:
        api: AnnotationQueuesApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        annotation_queue: Annotation queue ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved annotation queue ID.

    Raises:
        NotFoundError: If the annotation queue name or ID cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(annotation_queue):
        return annotation_queue

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "annotation queue",
            annotation_queue,
            hint=(
                "Provide 'space' so the annotation queue name can be resolved, "
                "or provide the annotation queue ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_annotation_queues(
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=annotation_queue,
            limit=100,
            cursor=cursor,
        )
        for q in require_operation_value(
            response.annotation_queues, field="response.annotation_queues"
        ):
            if q.name == annotation_queue:
                logger.debug(
                    "Resolved annotation queue '%s' → %s",
                    annotation_queue,
                    q.id,
                )
                return require_operation_value(
                    q.id, field="annotation_queue.id"
                )
            if q.name is not None:
                available.append(q.name)
        cursor = _next_cursor(
            response, field="annotation_queue_list.pagination"
        )
        if not cursor:
            break

    raise NotFoundError("annotation queue", annotation_queue, available)


def _find_task_id(
    api: TasksApi,
    spaces_api: SpacesApi,
    task: str,
    space: str | None,
) -> str:
    """Resolve a task ID or name to a task ID.

    The default task list leaves out Decision Judge evaluation tasks, so when
    the name is not found, the lookup is repeated for those tasks.

    Args:
        api: TasksApi instance.
        spaces_api: SpacesApi instance, used to resolve a space name to an
            exact ID before the list call.
        task: Task ID or name.
        space: Space ID or name used to filter the lookup.

    Returns:
        The resolved task ID.

    Raises:
        NotFoundError: If the task name cannot be found.
        AmbiguousNameError: If *space* is a name that matches more than one
            space.
    """
    if is_resource_id(task):
        return task

    resolved_space = _resolve_resource(space)
    if not resolved_space.is_set():
        raise NotFoundError(
            "task",
            task,
            hint=(
                "Provide 'space' so the task name can be resolved, "
                "or provide the task ID instead of the name."
            ),
        )

    if resolved_space.is_name():
        resolved_space = ResolvedIdentifier(
            id=_find_space_id(spaces_api, resolved_space.name)  # type:ignore
        )

    available: list[str] = []

    filters: list[dict[str, Any]] = [
        {},
        {"type": TaskType.DECISION_JUDGE_EVALUATION},
    ]
    for index, extra in enumerate(filters):
        cursor: str | None = None
        while True:
            try:
                response = api.list_tasks(
                    space_id=resolved_space.id,
                    space_name=resolved_space.name,
                    name=task,
                    limit=_LIST_PAGE_SIZE,
                    cursor=cursor,
                    **extra,
                )
            except ApiException as exc:
                if index > 0 and _is_unsupported_filter(exc):
                    break
                raise
            for t in require_operation_value(
                response.tasks, field="response.tasks"
            ):
                if t.name == task:
                    logger.debug("Resolved task '%s' → %s", task, t.id)
                    return require_operation_value(t.id, field="task.id")
                if t.name is not None and t.name not in available:
                    available.append(t.name)
            cursor = _next_cursor(response, field="task_list.pagination")
            if not cursor:
                break

    raise NotFoundError("task", task, available)


def _find_organization_id(api: OrganizationsApi, organization: str) -> str:
    """Resolve an organization ID or name to an organization ID.

    If *organization* is a base64-encoded identifier it is returned as-is.
    Otherwise, the list organizations endpoint is called to find an exact name
    match.

    Args:
        api: OrganizationsApi instance.
        organization: Organization ID or name.

    Returns:
        The resolved organization ID.

    Raises:
        NotFoundError: If the organization name cannot be found.
    """
    if is_resource_id(organization):
        return organization

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_organizations(
            name=organization,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for org in require_operation_value(
            response.organizations, field="response.organizations"
        ):
            if org.name == organization:
                logger.debug(
                    "Resolved organization '%s' → %s", organization, org.id
                )
                return require_operation_value(org.id, field="organization.id")
            if org.name is not None:
                available.append(org.name)
        cursor = _next_cursor(response, field="organization_list.pagination")
        if not cursor:
            break

    raise NotFoundError("organization", organization, available)


def _find_webhook_id(
    api: WebhooksApi,
    organizations_api: OrganizationsApi,
    webhook: str,
    organization: str | None,
) -> str:
    """Resolve a webhook by ID or name and return its unique ID.

    Args:
        api: WebhooksApi instance.
        organizations_api: OrganizationsApi instance, used to resolve an
            organization name to an exact ID before the list call.
        webhook: Webhook ID or name.
        organization: Organization ID or name used to scope the lookup.
            Required when *webhook* is a name, since names are unique only
            within an organization.

    Returns:
        The resolved webhook ID.

    Raises:
        NotFoundError: If the webhook name or ID cannot be found, or if a
            name is given without an organization.
    """
    if is_resource_id(webhook):
        return webhook

    if organization is None:
        raise NotFoundError(
            "webhook",
            webhook,
            hint=(
                "Provide 'organization' so the webhook name can be resolved, "
                "or provide the webhook ID instead of the name."
            ),
        )

    org_id = _find_organization_id(organizations_api, organization)

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_webhooks(
            org_id=org_id,
            name=webhook,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for w in require_operation_value(
            response.webhooks, field="response.webhooks"
        ):
            if w.name == webhook:
                logger.debug("Resolved webhook '%s' → %s", webhook, w.id)
                return require_operation_value(w.id, field="webhook.id")
            if w.name is not None:
                available.append(w.name)
        cursor = _next_cursor(response, field="webhook_list.pagination")
        if not cursor:
            break

    raise NotFoundError("webhook", webhook, available)


def _find_role_id(api: RolesApi, role: str) -> str:
    """Resolve a role ID or name to a role ID.

    Args:
        api: RolesApi instance.
        role: Role ID or name.

    Returns:
        The resolved role ID.

    Raises:
        NotFoundError: If the role name cannot be found.
    """
    if is_resource_id(role):
        return role

    available: list[str] = []
    cursor: str | None = None

    while True:
        response = api.list_roles(limit=_LIST_PAGE_SIZE, cursor=cursor)
        for r in require_operation_value(
            response.roles, field="response.roles"
        ):
            if r.name == role:
                logger.debug("Resolved role '%s' → %s", role, r.id)
                return require_operation_value(r.id, field="role.id")
            if r.name is not None:
                available.append(r.name)
        cursor = _next_cursor(response, field="role_list.pagination")
        if not cursor:
            break

    raise NotFoundError("role", role, available)


def _find_user_id_by_email(api: UsersApi, email: str) -> str:
    """Resolve a user email address to a user ID.

    Performs a case-insensitive exact match against the ``email``
    field, paginating through results until a match is found.

    Args:
        api: UsersApi instance.
        email: Email address to look up.

    Returns:
        The resolved user ID.

    Raises:
        NotFoundError: If no user with the given email is found.
    """
    cursor: str | None = None

    while True:
        response = api.list_users(
            email=email,
            limit=_LIST_PAGE_SIZE,
            cursor=cursor,
        )
        for u in require_operation_value(
            response.users, field="response.users"
        ):
            if (
                require_operation_value(u.email, field="user.email").lower()
                == email.lower()
            ):
                logger.debug("Resolved user email '%s' → %s", email, u.id)
                return require_operation_value(u.id, field="user.id")
        cursor = _next_cursor(response, field="user_list.pagination")
        if not cursor:
            break

    raise NotFoundError("user", email)
