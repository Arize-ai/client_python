"""Guard handwritten SDK response models against closed wire enums."""

from enum import Enum
from types import UnionType
from typing import Annotated, Union, get_args, get_origin

import pytest
from pydantic import BaseModel

from arize.evaluators.types import DecisionJudgeConfig, EvaluatorWithVersion
from arize.organizations.types import OrganizationMembership
from arize.spaces.types import SpaceMembership
from arize.users.types import CreateUserResponse, User, UserStatus
from arize.utils.response import ResponseEnum

PUBLIC_RESPONSE_MODELS = (
    User,
    CreateUserResponse,
    SpaceMembership,
    OrganizationMembership,
    DecisionJudgeConfig,
    EvaluatorWithVersion,
)


def _unwrap(annotation: object) -> object:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return annotation


def _is_enum(annotation: object) -> bool:
    annotation = _unwrap(annotation)
    return isinstance(annotation, type) and issubclass(annotation, Enum)


def _has_bare_enum(annotation: object) -> bool:
    annotation = _unwrap(annotation)
    if _is_enum(annotation):
        return True
    args = get_args(annotation)
    if get_origin(annotation) in (Union, UnionType) and any(
        _unwrap(arg) is str for arg in args
    ):
        args = tuple(arg for arg in args if not _is_enum(arg))
    return any(_has_bare_enum(arg) for arg in args)


@pytest.mark.unit
@pytest.mark.parametrize("model", PUBLIC_RESPONSE_MODELS)
def test_response_enum_fields_allow_unfamiliar_strings(
    model: type[BaseModel],
) -> None:
    bare_fields = [
        name
        for name, field in model.model_fields.items()
        if _has_bare_enum(field.annotation)
    ]
    assert not bare_fields, (
        f"{model.__name__} has closed response enums in {bare_fields}; "
        "use ResponseEnum for wire enum fields"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (UserStatus, True),
        (UserStatus | None, True),
        (list[UserStatus] | str, True),
        (ResponseEnum[UserStatus] | None, False),
        (list[ResponseEnum[UserStatus]], False),
    ],
)
def test_response_enum_guard_detects_bare_enums(annotation, expected) -> None:
    assert _has_bare_enum(annotation) is expected
