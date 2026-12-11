"""Arize SDK for model observability and LLM tracing."""

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, cast

from arize._generated.api_client import models
from arize._generated.api_client.exceptions import ApiException
from arize._generated.api_client.models.problem import Problem
from arize.annotation_configs.types import (
    ListAnnotationConfigsResponse as _DomainListAnnotationConfigsResponse,
)
from arize.client import ArizeClient
from arize.config import SDKConfiguration
from arize.evaluators.types import (
    ListEvaluatorVersionsResponse as _DomainListEvaluatorVersionsResponse,
)
from arize.exceptions.spaces import AmbiguousNameError
from arize.integrations.types import (
    ListIntegrationsResponse as _DomainListIntegrationsResponse,
)
from arize.regions import Region
from arize.tasks.types import (
    ListTasksResponse as _DomainListTasksResponse,
)
from arize.users.types import BulkDeleteResponse, BulkUserDeletionResult
from arize.users.types import BulkDeleteResponse as _DomainBulkDeleteResponse
from arize.users.types import (
    ListUsersResponse as _DomainUserListResponse,
)
from arize.utils.resolve import NotFoundError

if TYPE_CHECKING:
    import pandas as pd

# Attach a NullHandler by default in the top-level package
# so that if no configuration is installed, nothing explodes.
logging.getLogger("arize").addHandler(logging.NullHandler())

# Opt-in env-based logging
try:
    from .logging import auto_configure_from_env

    auto_configure_from_env()
except Exception:  # noqa: S110
    # Intentionally silent: logging configuration is optional and should never
    # prevent SDK initialization. Users can configure logging explicitly if needed.
    pass

__all__ = [
    "AmbiguousNameError",
    "ApiException",
    "ArizeClient",
    "BulkDeleteResponse",
    "BulkUserDeletionResult",
    "NotFoundError",
    "Problem",
    "Region",
    "SDKConfiguration",
]


def _pivot_annotations(row: dict, prefix: str = "annotation") -> dict:
    """Replace the ``annotations`` list with per-annotation named columns.

    Each ``Annotation`` dict is expanded into named columns:
      - ``annotation.<name>.score``
      - ``annotation.<name>.label``
      - ``annotation.<name>.text``
      - ``annotation.<name>.updated_at``
      - ``annotation.<name>.annotator_email``
      - ``annotation.<name>.annotator_id``

    Only non-None values are emitted. The original ``annotations`` key is
    removed from the row.
    """
    annotations = row.pop("annotations", None)
    if not annotations:
        return row
    for ann in annotations:
        name = ann.get("name")
        if not name:
            continue
        for field in ("score", "label", "text", "updated_at"):
            val = ann.get(field)
            if val is not None:
                row[f"{prefix}.{name}.{field}"] = val
        annotator = ann.get("annotator")
        if annotator:
            if annotator.get("email") is not None:
                row[f"{prefix}.{name}.annotator_email"] = annotator["email"]
            if annotator.get("id") is not None:
                row[f"{prefix}.{name}.annotator_id"] = annotator["id"]
    return row


def make_to_df(
    field_name: str,
    flatten_annotations: bool = False,
    flatten_roles: bool = False,
) -> "Callable[..., pd.DataFrame]":
    """Return a ``to_df`` method bound to *field_name* on a list-response model.

    Args:
        field_name: Name of the list field on the response object (e.g.
            ``"users"``, ``"datasets"``).
        flatten_annotations: If ``True``, pivot the ``annotations`` list into
            per-annotation named columns.
        flatten_roles: If ``True``, unwrap role entries in the ``roles`` list.

    Returns:
        A ``to_df`` function suitable for assignment as a class method.
    """

    def to_df(
        self: object,
        by_alias: bool = False,
        exclude_none: str | bool = True,
        json_normalize: bool = False,
        convert_dtypes: bool = True,
        expand_field: str = "additional_properties",
        expand_prefix: str = "",
    ) -> "pd.DataFrame":
        """Convert a list of objects to a :class:`pandas.DataFrame`.

        Behavior:
          - If an item is a Pydantic v2 model, use `.model_dump(by_alias=...)`.
          - If an item is a mapping (dict-like), use it as-is.
          - Otherwise, raise a ValueError (unsupported row type).

        Args:
            self (object): The object instance containing the field to convert.
            by_alias (bool): Use field aliases when dumping Pydantic models.
            exclude_none (str | bool): Control None/NaN column dropping.
                - False: keep Nones as-is
                - "all": drop columns where all values are None/NaN
                - "any": drop columns where any value is None/NaN
                - True: alias for "all"
            json_normalize (bool): If True, flatten nested dicts via
                ``pandas.json_normalize``.
            convert_dtypes (bool): If True, call ``DataFrame.convert_dtypes()``
                at the end.
            expand_field (str): If set, look for this field in each row and
                expand its keys into top-level columns.
            expand_prefix (str): If set, prefix expanded column names with this
                string.

        Returns:
            pandas.DataFrame: The converted DataFrame.
        """
        import pandas as pd

        items = getattr(self, field_name, []) or []

        rows = []
        for it in items:
            if hasattr(it, "model_dump"):  # Pydantic v2 object
                row = it.model_dump(by_alias=by_alias)
            elif isinstance(it, Mapping):  # Plain mapping
                row = dict(it)  # Make a copy to avoid mutating the original
            else:
                raise ValueError(
                    f"Cannot convert item of type {type(it)} to DataFrame row"
                )

            if flatten_roles and row.get("roles") is not None:
                row["roles"] = [
                    role.get("actual_instance", role) for role in row["roles"]
                ]

            # --- one-level expansion (no recursion) ---
            if expand_field and isinstance(row.get(expand_field), Mapping):
                nested = dict(row.pop(expand_field))
                if expand_prefix:
                    nested = {
                        f"{expand_prefix}{k}": v for k, v in nested.items()
                    }
                # nested keys win only if you want them to; swap order if not
                row = {**row, **nested}

            # --- flatten annotations list into named columns ---
            if flatten_annotations and "annotations" in row:
                row = _pivot_annotations(row)

            rows.append(row)

        df = (
            pd.json_normalize(rows, sep=".")
            if json_normalize
            else pd.DataFrame(rows)
        )

        # Drop None/NaN columns if requested
        if exclude_none in ("any", "all", True):
            drop_how: Literal["any", "all"] = (
                "all"
                if exclude_none is True
                else cast("Literal['any', 'all']", exclude_none)
            )
            df.dropna(axis=1, how=drop_how, inplace=True)

        if convert_dtypes:
            df = df.convert_dtypes()
        return df

    return to_df


def make_oneof_list_to_df(field_name: str) -> "Callable[..., pd.DataFrame]":
    """Return a ``to_df`` method for a oneOf-wrapped list-response field.

    For a list field whose items are a generated oneOf wrapper (e.g.
    ``ApiKey``, ``AnnotationConfig``). Defaults to expanding ``actual_instance``
    so the oneOf wrapper internals
    are flattened into user-facing columns, and drops the wrapper's own
    bookkeeping columns (``one_of_schemas``, ``discriminator_value_class_map``).

    Args:
        field_name: Name of the list field on the response object (e.g.
            ``"annotation_configs"``, ``"api_keys"``).

    Returns:
        A ``to_df`` function suitable for assignment as a class method.
    """
    base_to_df = make_to_df(field_name)

    def to_df(
        self: object,
        by_alias: bool = False,
        exclude_none: str | bool = True,
        json_normalize: bool = False,
        convert_dtypes: bool = True,
        expand_field: str = "actual_instance",
        expand_prefix: str = "",
    ) -> "pd.DataFrame":
        df = base_to_df(
            self,
            by_alias=by_alias,
            exclude_none=exclude_none,
            json_normalize=json_normalize,
            convert_dtypes=convert_dtypes,
            expand_field=expand_field,
            expand_prefix=expand_prefix,
        )
        return df.drop(
            columns=["one_of_schemas", "discriminator_value_class_map"],
            errors="ignore",
        )

    return to_df


# Monkey-patch convenience methods onto generated response models
# Type ignore comments needed: mypy can't verify runtime attribute additions
models.ListDatasetExamplesResponse.to_df = make_to_df(  # type: ignore[attr-defined]
    "examples", flatten_annotations=True
)
models.ListDatasetsResponse.to_df = make_to_df("datasets")  # type: ignore[attr-defined]
models.ListExperimentsResponse.to_df = make_to_df("experiments")  # type: ignore[attr-defined]
models.ListExperimentRunsResponse.to_df = make_to_df(  # type: ignore[attr-defined]
    "experiment_runs", flatten_annotations=True
)
models.ListProjectsResponse.to_df = make_to_df("projects")  # type: ignore[attr-defined]
models.ListAnnotationConfigsResponse.to_df = make_oneof_list_to_df(  # type: ignore[attr-defined]
    "annotation_configs"
)
models.ListSpansResponse.to_df = make_to_df(  # type: ignore[attr-defined]
    "spans", flatten_annotations=True
)
models.ListTracesResponse.to_df = make_to_df("traces")  # type: ignore[attr-defined]
models.ListSpacesResponse.to_df = make_to_df("spaces")  # type: ignore[attr-defined]
models.ListSpaceUsersResponse.to_df = make_to_df("users", flatten_roles=True)  # type: ignore[attr-defined]
models.ListDashboardsResponse.to_df = make_to_df("dashboards")  # type: ignore[attr-defined]
models.ListDashboardWidgetsResponse.to_df = make_to_df("widgets")  # type: ignore[attr-defined]
models.ListApiKeysResponse.to_df = make_oneof_list_to_df("api_keys")  # type: ignore[attr-defined]
models.ListAnnotationQueueRecordsResponse.to_df = make_to_df("records")  # type: ignore[attr-defined]
models.ListAnnotationQueuesResponse.to_df = make_to_df("annotation_queues")  # type: ignore[attr-defined]
models.ListEvaluatorsResponse.to_df = make_to_df("evaluators")  # type: ignore[attr-defined]
models.ListEvaluatorVersionsResponse.to_df = make_to_df("evaluator_versions")  # type: ignore[attr-defined]
models.ListPromptsResponse.to_df = make_to_df("prompts")  # type: ignore[attr-defined]
models.ListPromptVersionsResponse.to_df = make_to_df("prompt_versions")  # type: ignore[attr-defined]
models.ListRolesResponse.to_df = make_to_df("roles")  # type: ignore[attr-defined]
models.ListRoleBindingsResponse.to_df = make_to_df("role_bindings")  # type: ignore[attr-defined]
models.ListTasksResponse.to_df = make_to_df("tasks")  # type: ignore[attr-defined]
models.ListTaskRunsResponse.to_df = make_to_df("task_runs")  # type: ignore[attr-defined]
models.ListOrganizationsResponse.to_df = make_to_df("organizations")  # type: ignore[attr-defined]
models.ListUsersResponse.to_df = make_to_df("users")  # type: ignore[attr-defined]
models.ListResourceRestrictionsResponse.to_df = make_to_df(  # type: ignore[attr-defined]
    "resource_restrictions"
)
models.ListWebhooksResponse.to_df = make_to_df("webhooks")  # type: ignore[attr-defined]
models.ListWebhookDeliveryAttemptsResponse.to_df = make_to_df(  # type: ignore[attr-defined]
    "delivery_attempts"
)
models.ListWebhookSubscriptionsResponse.to_df = make_to_df("subscriptions")  # type: ignore[attr-defined]

# Monkey-patch domain list-response types so .to_df() works on the
# SDK-typed objects returned by sub-clients (e.g. client.users.list()).
_DomainUserListResponse.to_df = make_to_df("users")  # type: ignore[attr-defined]
_DomainBulkDeleteResponse.to_df = make_to_df("results")  # type: ignore[attr-defined]
_DomainListTasksResponse.to_df = make_to_df("tasks")  # type: ignore[attr-defined]
_DomainListIntegrationsResponse.to_df = make_to_df("integrations")  # type: ignore[attr-defined]
_DomainListEvaluatorVersionsResponse.to_df = make_to_df("evaluator_versions")  # type: ignore[attr-defined]
_DomainListAnnotationConfigsResponse.to_df = make_to_df("annotation_configs")  # type: ignore[attr-defined]
