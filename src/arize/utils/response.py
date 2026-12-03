"""Checks for response values needed by SDK operations."""

from enum import Enum
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, Field, StrictStr

from arize.exceptions import MissingResponseFieldError

T = TypeVar("T")
EnumT = TypeVar("EnumT", bound=Enum)
ResponseEnum = Annotated[EnumT | StrictStr, Field(union_mode="left_to_right")]


class UnfamiliarPredefinedRole(BaseModel):
    """A predefined role name returned by a newer server."""

    type: Literal["PREDEFINED"]
    name: StrictStr

    def __str__(self) -> str:
        """Return the role name as received from the server."""
        return self.name


ResponseRole = Annotated[
    T | UnfamiliarPredefinedRole, Field(union_mode="left_to_right")
]


def require_operation_value(value: T | None, *, field: str) -> T:
    """Return a required operation value or explain why it is unavailable."""
    if value is None:
        raise MissingResponseFieldError(field)
    return value


def coerce_response_role(
    value: object,
    *,
    wrapper_type: type[BaseModel],
    predefined_response_type: type[BaseModel],
    custom_response_type: type[BaseModel],
    predefined_type: type[BaseModel],
    custom_type: type[BaseModel],
) -> object:
    """Unwrap a generated response role for the public SDK model."""
    if not isinstance(value, wrapper_type):
        return value
    actual = getattr(value, "actual_instance", None)
    if isinstance(actual, predefined_response_type):
        name = require_operation_value(
            getattr(actual, "name", None), field="role.name"
        )
        if isinstance(name, str) and not isinstance(name, Enum):
            return UnfamiliarPredefinedRole(type="PREDEFINED", name=name)
        return predefined_type.model_validate({"name": name})
    if isinstance(actual, custom_response_type):
        return custom_type.model_validate(
            {
                "id": require_operation_value(
                    getattr(actual, "id", None), field="role.id"
                ),
                "name": getattr(actual, "name", None),
            }
        )
    if actual is None:
        raise MissingResponseFieldError("role.actual_instance")
    raise TypeError(f"Unknown role type: {type(actual)!r}")
