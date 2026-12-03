"""Public type re-exports for the evaluators subdomain."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, field_validator

from arize._generated.api_client.models.code_config import CodeConfig
from arize._generated.api_client.models.code_config_request import (
    CodeConfigRequest,
)
from arize._generated.api_client.models.create_code_evaluator_version_request import (
    CreateCodeEvaluatorVersionRequest,
)
from arize._generated.api_client.models.create_decision_judge_evaluator_version_request import (
    CreateDecisionJudgeEvaluatorVersionRequest,
)
from arize._generated.api_client.models.create_evaluator_version_request import (
    CreateEvaluatorVersionRequest,
)
from arize._generated.api_client.models.create_remote_evaluator_version_request import (
    CreateRemoteEvaluatorVersionRequest,
)
from arize._generated.api_client.models.create_template_evaluator_version_request import (
    CreateTemplateEvaluatorVersionRequest,
)
from arize._generated.api_client.models.custom_code_config import (
    CustomCodeConfig,
)
from arize._generated.api_client.models.custom_code_config_request import (
    CustomCodeConfigRequest,
)
from arize._generated.api_client.models.data_granularity import DataGranularity
from arize._generated.api_client.models.decision_judge_boolean_criteria import (
    DecisionJudgeBooleanCriteria,
)
from arize._generated.api_client.models.decision_judge_boolean_criteria_input import (
    DecisionJudgeBooleanCriteriaInput,
)
from arize._generated.api_client.models.decision_judge_boolean_question import (
    DecisionJudgeBooleanQuestion,
)
from arize._generated.api_client.models.decision_judge_boolean_question_input import (
    DecisionJudgeBooleanQuestionInput,
)
from arize._generated.api_client.models.decision_judge_choice_criteria import (
    DecisionJudgeChoiceCriteria,
)
from arize._generated.api_client.models.decision_judge_choice_criteria_input import (
    DecisionJudgeChoiceCriteriaInput,
)
from arize._generated.api_client.models.decision_judge_choice_question import (
    DecisionJudgeChoiceQuestion,
)
from arize._generated.api_client.models.decision_judge_choice_question_input import (
    DecisionJudgeChoiceQuestionInput,
)
from arize._generated.api_client.models.decision_judge_config import (
    DecisionJudgeConfig as _GenDecisionJudgeConfig,
)
from arize._generated.api_client.models.decision_judge_config_input import (
    DecisionJudgeConfigInput,
)
from arize._generated.api_client.models.decision_judge_question import (
    DecisionJudgeQuestion as _GenDecisionJudgeQuestion,
)
from arize._generated.api_client.models.decision_judge_question_input import (
    DecisionJudgeQuestionInput,
)
from arize._generated.api_client.models.decision_judge_score_criteria import (
    DecisionJudgeScoreCriteria,
)
from arize._generated.api_client.models.decision_judge_score_criteria_input import (
    DecisionJudgeScoreCriteriaInput,
)
from arize._generated.api_client.models.decision_judge_score_question import (
    DecisionJudgeScoreQuestion,
)
from arize._generated.api_client.models.decision_judge_score_question_input import (
    DecisionJudgeScoreQuestionInput,
)
from arize._generated.api_client.models.delete_evaluator_versions_response import (
    DeleteEvaluatorVersionsResponse,
)
from arize._generated.api_client.models.evaluator import Evaluator
from arize._generated.api_client.models.evaluator_llm_config import (
    EvaluatorLlmConfig,
)
from arize._generated.api_client.models.evaluator_llm_config_request import (
    EvaluatorLlmConfigRequest,
)
from arize._generated.api_client.models.evaluator_type import EvaluatorType

# Imported under private aliases so our SDK wrappers can claim the public names.
from arize._generated.api_client.models.evaluator_version import (
    EvaluatorVersion as _GenEvaluatorVersion,
)
from arize._generated.api_client.models.evaluator_version_code import (
    EvaluatorVersionCode as _GenEvaluatorVersionCode,
)
from arize._generated.api_client.models.evaluator_version_decision_judge import (
    EvaluatorVersionDecisionJudge as _GenEvaluatorVersionDecisionJudge,
)

# Harness and remote versions expose only common version metadata; their
# configurations are not yet accessible via the REST API, so the generated
# models are re-exported directly with no SDK-side unwrapping.
from arize._generated.api_client.models.evaluator_version_harness import (
    EvaluatorVersionHarness,
)
from arize._generated.api_client.models.evaluator_version_remote import (
    EvaluatorVersionRemote,
)
from arize._generated.api_client.models.evaluator_version_template import (
    EvaluatorVersionTemplate,
)
from arize._generated.api_client.models.list_evaluator_templates_response import (
    ListEvaluatorTemplatesResponse,
)
from arize._generated.api_client.models.list_evaluators_response import (
    ListEvaluatorsResponse,
)
from arize._generated.api_client.models.managed_code_config import (
    ManagedCodeConfig,
)
from arize._generated.api_client.models.managed_code_config_request import (
    ManagedCodeConfigRequest,
)
from arize._generated.api_client.models.managed_code_evaluator import (
    ManagedCodeEvaluator,
)
from arize._generated.api_client.models.optimization_direction import (
    OptimizationDirection,
)
from arize._generated.api_client.models.pagination_metadata import (
    PaginationMetadata,
)
from arize._generated.api_client.models.remote_config import RemoteConfig
from arize._generated.api_client.models.remote_config_input import (
    RemoteConfigInput,
)
from arize._generated.api_client.models.static_param import StaticParam
from arize._generated.api_client.models.static_param_default_value import (
    StaticParamDefaultValue,
)
from arize._generated.api_client.models.static_param_request import (
    StaticParamRequest,
)
from arize._generated.api_client.models.static_param_type import StaticParamType
from arize._generated.api_client.models.template_config import TemplateConfig
from arize._generated.api_client.models.template_config_input import (
    TemplateConfigInput,
)
from arize.utils.response import ResponseEnum


class EvaluatorVersionCode(BaseModel):
    """SDK view of the generated ``EvaluatorVersionCode`` with ``code_config`` unwrapped.

    The ``code_config`` field holds the concrete inner type
    (:class:`CustomCodeConfig` or :class:`ManagedCodeConfig`) instead of the
    oneOf wrapper :class:`CodeConfig`, so ``model_dump()`` and attribute access
    work as expected.
    """

    id: str
    evaluator_id: str
    commit_hash: str
    commit_message: str | None = None
    created_at: datetime
    created_by_user_id: str | None = None
    type: str
    code_config: CustomCodeConfig | ManagedCodeConfig

    model_config = ConfigDict(from_attributes=True)

    @field_validator("code_config", mode="before")
    @classmethod
    def _coerce_code_config(
        cls, v: object
    ) -> CustomCodeConfig | ManagedCodeConfig:
        if isinstance(v, CodeConfig):
            if v.actual_instance is None:
                raise ValueError("CodeConfig wrapper has actual_instance=None")
            return v.actual_instance
        return v  # type: ignore[return-value]


DecisionJudgeQuestionVariant = (
    DecisionJudgeBooleanQuestion
    | DecisionJudgeChoiceQuestion
    | DecisionJudgeScoreQuestion
)
"""A Decision Judge question as read back from the API, unwrapped to its concrete type."""

DecisionJudgeQuestionInputVariant = (
    DecisionJudgeBooleanQuestionInput
    | DecisionJudgeChoiceQuestionInput
    | DecisionJudgeScoreQuestionInput
)
"""A Decision Judge question in a write request, as its concrete type."""


class DecisionJudgeConfig(BaseModel):
    """SDK view of the generated ``DecisionJudgeConfig`` with ``questions`` unwrapped.

    Each item of ``questions`` holds the concrete question type
    (:class:`DecisionJudgeBooleanQuestion`, :class:`DecisionJudgeChoiceQuestion`,
    or :class:`DecisionJudgeScoreQuestion`) instead of the oneOf wrapper
    ``DecisionJudgeQuestion``. Narrow on ``question.type``.
    """

    ai_integration_id: str
    model_name: str
    state_template: str
    questions: list[DecisionJudgeQuestionVariant]
    data_granularity: ResponseEnum[DataGranularity] | None = None

    model_config = ConfigDict(from_attributes=True)

    @field_validator("questions", mode="before")
    @classmethod
    def _coerce_questions(cls, v: object) -> list[DecisionJudgeQuestionVariant]:
        result = []
        for item in v:  # type: ignore[attr-defined]
            if isinstance(item, _GenDecisionJudgeQuestion):
                if item.actual_instance is None:
                    raise ValueError(
                        "DecisionJudgeQuestion wrapper has actual_instance=None"
                    )
                item = item.actual_instance
            result.append(item)
        return result


class EvaluatorVersionDecisionJudge(BaseModel):
    """SDK view of the generated ``EvaluatorVersionDecisionJudge``.

    ``decision_judge_config`` is a :class:`DecisionJudgeConfig` whose
    ``questions`` hold the concrete question types instead of oneOf wrappers.
    """

    id: str
    evaluator_id: str
    commit_hash: str
    commit_message: str | None = None
    created_at: datetime
    created_by_user_id: str | None = None
    type: str
    decision_judge_config: DecisionJudgeConfig

    model_config = ConfigDict(from_attributes=True)

    @field_validator("decision_judge_config", mode="before")
    @classmethod
    def _coerce_decision_judge_config(cls, v: object) -> DecisionJudgeConfig:
        if isinstance(v, _GenDecisionJudgeConfig):
            return DecisionJudgeConfig.model_validate(v, from_attributes=True)
        return v  # type: ignore[return-value]


def _to_sdk_version(
    v: object,
) -> (
    EvaluatorVersionCode
    | EvaluatorVersionTemplate
    | EvaluatorVersionHarness
    | EvaluatorVersionRemote
    | EvaluatorVersionDecisionJudge
):
    if isinstance(v, _GenEvaluatorVersion):
        v = v.actual_instance
    if isinstance(v, _GenEvaluatorVersionCode):
        return EvaluatorVersionCode.model_validate(v, from_attributes=True)
    if isinstance(v, _GenEvaluatorVersionDecisionJudge):
        return EvaluatorVersionDecisionJudge.model_validate(
            v, from_attributes=True
        )
    return v  # type: ignore[return-value]


class EvaluatorWithVersion(BaseModel):
    """SDK view of the generated ``EvaluatorWithVersion`` with ``version`` unwrapped.

    The ``version`` field holds the concrete inner type
    (:class:`EvaluatorVersionCode` for code evaluators,
    :class:`EvaluatorVersionTemplate` for template evaluators,
    :class:`EvaluatorVersionHarness` for harness evaluators,
    :class:`EvaluatorVersionRemote` for remote evaluators, or
    :class:`EvaluatorVersionDecisionJudge` for Decision Judge evaluators)
    instead of the oneOf wrapper.
    """

    id: str
    name: str
    description: str | None = None
    type: ResponseEnum[EvaluatorType]
    space_id: str
    created_at: datetime
    updated_at: datetime
    created_by_user_id: str | None = None
    version: (
        EvaluatorVersionCode
        | EvaluatorVersionTemplate
        | EvaluatorVersionHarness
        | EvaluatorVersionRemote
        | EvaluatorVersionDecisionJudge
    )

    model_config = ConfigDict(from_attributes=True)

    @field_validator("version", mode="before")
    @classmethod
    def _coerce_version(
        cls, v: object
    ) -> (
        EvaluatorVersionCode
        | EvaluatorVersionTemplate
        | EvaluatorVersionHarness
        | EvaluatorVersionRemote
        | EvaluatorVersionDecisionJudge
    ):
        return _to_sdk_version(v)


class ListEvaluatorVersionsResponse(BaseModel):
    """SDK view of the generated ``ListEvaluatorVersionsResponse`` with each version unwrapped."""

    evaluator_versions: list[
        EvaluatorVersionCode
        | EvaluatorVersionTemplate
        | EvaluatorVersionHarness
        | EvaluatorVersionRemote
        | EvaluatorVersionDecisionJudge
    ]
    pagination: PaginationMetadata

    model_config = ConfigDict(from_attributes=True)

    @field_validator("evaluator_versions", mode="before")
    @classmethod
    def _coerce_evaluator_versions(
        cls, v: object
    ) -> list[
        EvaluatorVersionCode
        | EvaluatorVersionTemplate
        | EvaluatorVersionHarness
        | EvaluatorVersionRemote
        | EvaluatorVersionDecisionJudge
    ]:
        return [_to_sdk_version(item) for item in v]  # type: ignore[attr-defined]


__all__ = [
    "CodeConfig",
    "CodeConfigRequest",
    "CreateCodeEvaluatorVersionRequest",
    "CreateDecisionJudgeEvaluatorVersionRequest",
    "CreateEvaluatorVersionRequest",
    "CreateRemoteEvaluatorVersionRequest",
    "CreateTemplateEvaluatorVersionRequest",
    "CustomCodeConfig",
    "CustomCodeConfigRequest",
    "DataGranularity",
    "DecisionJudgeBooleanCriteria",
    "DecisionJudgeBooleanCriteriaInput",
    "DecisionJudgeBooleanQuestion",
    "DecisionJudgeBooleanQuestionInput",
    "DecisionJudgeChoiceCriteria",
    "DecisionJudgeChoiceCriteriaInput",
    "DecisionJudgeChoiceQuestion",
    "DecisionJudgeChoiceQuestionInput",
    "DecisionJudgeConfig",
    "DecisionJudgeConfigInput",
    "DecisionJudgeQuestionInput",
    "DecisionJudgeQuestionInputVariant",
    "DecisionJudgeQuestionVariant",
    "DecisionJudgeScoreCriteria",
    "DecisionJudgeScoreCriteriaInput",
    "DecisionJudgeScoreQuestion",
    "DecisionJudgeScoreQuestionInput",
    "DeleteEvaluatorVersionsResponse",
    "Evaluator",
    "EvaluatorLlmConfig",
    "EvaluatorLlmConfigRequest",
    "EvaluatorType",
    "EvaluatorVersionCode",
    "EvaluatorVersionDecisionJudge",
    "EvaluatorVersionHarness",
    "EvaluatorVersionRemote",
    "EvaluatorVersionTemplate",
    "EvaluatorWithVersion",
    "ListEvaluatorTemplatesResponse",
    "ListEvaluatorVersionsResponse",
    "ListEvaluatorsResponse",
    "ManagedCodeConfig",
    "ManagedCodeConfigRequest",
    "ManagedCodeEvaluator",
    "OptimizationDirection",
    "RemoteConfig",
    "RemoteConfigInput",
    "StaticParam",
    "StaticParamDefaultValue",
    "StaticParamRequest",
    "StaticParamType",
    "TemplateConfig",
    "TemplateConfigInput",
]
