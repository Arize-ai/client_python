"""Client implementation for managing integrations in the Arize platform."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    ParamSpec,
    TypedDict,
    TypeVar,
    overload,
)

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from arize._generated.api_client.models.create_evaluator_integration_config_input import (
    CreateEvaluatorIntegrationConfigInput,
)
from arize._generated.api_client.models.create_evaluator_integration_request import (
    CreateEvaluatorIntegrationRequest,
)
from arize._generated.api_client.models.create_integration_request import (
    CreateIntegrationRequest,
)
from arize._generated.api_client.models.trigger_integration_test_request import (
    TriggerIntegrationTestRequest,
)
from arize._generated.api_client.models.update_evaluator_integration_config_input import (
    UpdateEvaluatorIntegrationConfigInput,
)
from arize._generated.api_client.models.update_evaluator_integration_request import (
    UpdateEvaluatorIntegrationRequest,
)
from arize._generated.api_client.models.update_integration_request import (
    UpdateIntegrationRequest,
)
from arize._utils import unwrap_oneof
from arize.constants.config import DEFAULT_LIST_LIMIT
from arize.integrations.types import (
    CreateAnthropicConfig,
    CreateAwsBedrockAuth,
    CreateAwsBedrockBearerTokenAuth,
    CreateAwsBedrockConfig,
    CreateAwsBedrockDefaultAuth,
    CreateAwsBedrockProxyWithHeadersAuth,
    CreateAzureOpenAiConfig,
    CreateClientCertificateInput,
    CreateCloudflareConfig,
    CreateCustomAuth,
    CreateCustomConfig,
    CreateCustomDefaultAuth,
    CreateCustomOauth2ClientCredentialsAuth,
    CreateDeepSeekConfig,
    CreateFireworksConfig,
    CreateGeminiConfig,
    CreateLiteLlmConfig,
    CreateNvidiaNimConfig,
    CreateOpenAiConfig,
    CreatePerplexityConfig,
    CreateTogetherAiConfig,
    CreateTypeSafeAiConfig,
    CreateVertexAiConfig,
    IntegrationType,
    IntegrationValidationError,
    ListIntegrationsResponse,
    LlmIntegrationProvider,
    UpdateClientCertificateInput,
)
from arize.pre_releases import ReleaseStage, prerelease_endpoint
from arize.utils.resolve import (
    _find_integration_id,
    _find_space_id,
    _resolve_resource,
)
from arize.utils.unset import _UNSET, UNSET, is_provided

if TYPE_CHECKING:
    # builtins is needed to use builtins.list in type annotations because
    # the class has a list() method that shadows the built-in list type
    import builtins
    from collections.abc import Callable

    from arize._generated.api_client.api_client import ApiClient
    from arize.config import SDKConfiguration
    from arize.integrations.types import (
        AgentIntegration,
        CreateAgentRequestPresetInput,
        EvaluatorIntegration,
        IntegrationScopingRequest,
        LlmIntegration,
        TriggerIntegrationTestResponse,
        UpdateAgentRequestPresetInput,
    )

_CreateLlmProviderConfig = (
    CreateOpenAiConfig
    | CreateAzureOpenAiConfig
    | CreateAnthropicConfig
    | CreateGeminiConfig
    | CreateAwsBedrockConfig
    | CreateCustomConfig
    | CreateVertexAiConfig
    | CreateNvidiaNimConfig
    | CreateLiteLlmConfig
    | CreateFireworksConfig
    | CreateTogetherAiConfig
    | CreateDeepSeekConfig
    | CreateTypeSafeAiConfig
    | CreatePerplexityConfig
    | CreateCloudflareConfig
)

logger = logging.getLogger(__name__)

_BedrockAuthInput = (
    CreateAwsBedrockAuth
    | CreateAwsBedrockDefaultAuth
    | CreateAwsBedrockBearerTokenAuth
    | CreateAwsBedrockProxyWithHeadersAuth
)
_CustomAuthInput = (
    CreateCustomAuth
    | CreateCustomDefaultAuth
    | CreateCustomOauth2ClientCredentialsAuth
)


@dataclass(frozen=True)
class _LlmProviderSpec:
    create_config: type[_CreateLlmProviderConfig]
    clearable_on_update: tuple[str, ...] = ()


_LLM_PROVIDER_SPECS = {
    LlmIntegrationProvider.OPEN_AI: _LlmProviderSpec(CreateOpenAiConfig),
    LlmIntegrationProvider.AZURE_OPEN_AI: _LlmProviderSpec(
        CreateAzureOpenAiConfig, ("api_key", "headers")
    ),
    LlmIntegrationProvider.ANTHROPIC: _LlmProviderSpec(
        CreateAnthropicConfig, ("base_url",)
    ),
    LlmIntegrationProvider.GEMINI: _LlmProviderSpec(CreateGeminiConfig),
    LlmIntegrationProvider.AWS_BEDROCK: _LlmProviderSpec(
        CreateAwsBedrockConfig
    ),
    LlmIntegrationProvider.CUSTOM: _LlmProviderSpec(
        CreateCustomConfig, ("api_key", "headers", "client_certificate")
    ),
    LlmIntegrationProvider.VERTEX_AI: _LlmProviderSpec(CreateVertexAiConfig),
    LlmIntegrationProvider.NVIDIA_NIM: _LlmProviderSpec(
        CreateNvidiaNimConfig, ("api_key", "base_url", "headers")
    ),
    LlmIntegrationProvider.LITELLM: _LlmProviderSpec(
        CreateLiteLlmConfig, ("headers",)
    ),
    LlmIntegrationProvider.FIREWORKS: _LlmProviderSpec(CreateFireworksConfig),
    LlmIntegrationProvider.TOGETHER_AI: _LlmProviderSpec(
        CreateTogetherAiConfig
    ),
    LlmIntegrationProvider.DEEP_SEEK: _LlmProviderSpec(CreateDeepSeekConfig),
    LlmIntegrationProvider.TYPE_SAFE_AI: _LlmProviderSpec(
        CreateTypeSafeAiConfig
    ),
    LlmIntegrationProvider.PERPLEXITY: _LlmProviderSpec(CreatePerplexityConfig),
    LlmIntegrationProvider.CLOUDFLARE: _LlmProviderSpec(CreateCloudflareConfig),
}


class _LlmConfigPatch(TypedDict, total=False):
    api_key: str | None | UNSET
    is_function_calling_enabled: bool | UNSET
    auth: _BedrockAuthInput | _CustomAuthInput | UNSET
    base_url: str | None | UNSET
    headers: dict[str, str] | None | UNSET
    is_default_models_enabled: bool | UNSET
    model_names: list[str] | UNSET
    project_id: str | UNSET
    location: str | UNSET
    project_access_label: str | UNSET
    account_id: str | UNSET
    client_certificate: UpdateClientCertificateInput | None | UNSET


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _llm_argument_name(field: str) -> str:
    return (
        "function_calling_enabled"
        if field == "is_function_calling_enabled"
        else field
    )


def _validate_llm_update_fields(
    spec: _LlmProviderSpec, fields: dict[str, object]
) -> None:
    unexpected = (
        fields.keys() - spec.create_config.model_fields - {"name", "scopings"}
    )
    if unexpected:
        raise IntegrationValidationError(
            f"Unknown LLM config field {min(unexpected)}."
        )
    for field, value in fields.items():
        argument = _llm_argument_name(field)
        if isinstance(value, str) and not value.strip():
            raise IntegrationValidationError(f"{argument} must not be blank.")
        if value is None and field not in spec.clearable_on_update:
            raise IntegrationValidationError(f"{argument} cannot be null.")


def _validate_integration_input(
    build: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> _T:
    try:
        return build(*args, **kwargs)
    except ValidationError as exc:
        errors = exc.errors(
            include_input=False, include_context=False, include_url=False
        )
        cause = ValidationError.from_exception_data(
            exc.title,
            [
                {
                    "type": PydanticCustomError(error["type"], error["msg"]),
                    "loc": error["loc"],
                    "input": None,
                }
                for error in errors
            ],
            hide_input=True,
        )

    first_error = errors[0]
    path = [str(part) for part in first_error["loc"]] or ["config"]
    path[0] = _llm_argument_name(path[0])
    # Raising outside the handler keeps the sensitive original out of __context__.
    raise IntegrationValidationError(
        f"{'.'.join(path)}: {first_error['msg']}"
    ) from cause


@overload
def _normalize_llm_auth(
    auth: object, provider: Literal[LlmIntegrationProvider.AWS_BEDROCK]
) -> CreateAwsBedrockAuth: ...


@overload
def _normalize_llm_auth(
    auth: object, provider: Literal[LlmIntegrationProvider.CUSTOM]
) -> CreateCustomAuth: ...


@overload
def _normalize_llm_auth(
    auth: object, provider: LlmIntegrationProvider
) -> CreateAwsBedrockAuth | CreateCustomAuth: ...


def _normalize_llm_auth(
    auth: object, provider: LlmIntegrationProvider
) -> CreateAwsBedrockAuth | CreateCustomAuth:
    if isinstance(
        auth,
        (
            CreateAwsBedrockDefaultAuth,
            CreateAwsBedrockBearerTokenAuth,
            CreateAwsBedrockProxyWithHeadersAuth,
        ),
    ):
        auth = _validate_integration_input(
            CreateAwsBedrockAuth, actual_instance=auth
        )
    elif isinstance(
        auth, (CreateCustomDefaultAuth, CreateCustomOauth2ClientCredentialsAuth)
    ):
        auth = _validate_integration_input(
            CreateCustomAuth, actual_instance=auth
        )
    if not isinstance(auth, (CreateAwsBedrockAuth, CreateCustomAuth)):
        raise IntegrationValidationError(
            "auth must be an AWS Bedrock or Custom authentication model."
        )
    credentials = auth.actual_instance
    if credentials is None:
        raise IntegrationValidationError(
            "auth must contain an authentication model."
        )
    if provider is LlmIntegrationProvider.AWS_BEDROCK and not isinstance(
        auth, CreateAwsBedrockAuth
    ):
        raise IntegrationValidationError(
            "auth must be an AWS Bedrock authentication model."
        )
    if provider is LlmIntegrationProvider.CUSTOM and not isinstance(
        auth, CreateCustomAuth
    ):
        raise IntegrationValidationError(
            "auth must be a Custom authentication model."
        )
    for field in (
        "api_key",
        "base_url",
        "role_arn",
        "token_url",
        "client_id",
        "client_secret",
        "scopes",
        "audience",
    ):
        value = getattr(credentials, field, None)
        if isinstance(value, str) and not value.strip():
            raise IntegrationValidationError(f"auth.{field} must not be blank.")
    return auth


def _normalize_llm_auth_fields(
    fields: dict[str, object], provider: LlmIntegrationProvider
) -> None:
    auth = fields.get("auth")
    if auth is None:
        return
    if fields.get("api_key") is not None:
        raise IntegrationValidationError("Provide either api_key or auth.")
    fields["auth"] = _normalize_llm_auth(auth, provider)
    # Replacing auth also sets or clears the stored API key.
    fields.pop("api_key", None)


def _build_llm_update_request(
    provider: LlmIntegrationProvider,
    config: dict[str, Any],
    envelope: dict[str, Any],
) -> UpdateIntegrationRequest:
    from arize._generated import api_client as gen

    if "auth" in config:
        config = config | {"auth": gen.UpdateLlmAuth(config["auth"])}
    return gen.UpdateIntegrationRequest(
        actual_instance=gen.UpdateLlmIntegrationRequest(
            type=IntegrationType.LLM.value,
            config=gen.UpdateLlmConfig(provider=provider, **config),
            **envelope,
        )
    )


class IntegrationsClient:
    """Client for managing LLM, agent, and evaluator integrations.

    This class is primarily intended for internal use within the SDK. Users are
    highly encouraged to access resource-specific functionality via
    :class:`arize.ArizeClient`.

    The integrations client is a thin wrapper around the generated REST API
    client, using the shared generated API client owned by
    :class:`arize.config.SDKConfiguration`.

    Integrations are polymorphic: ``LLM`` integrations configure a model
    provider (``OPEN_AI``, ``AZURE_OPEN_AI``, ``ANTHROPIC``, ``GEMINI``, ``AWS_BEDROCK``,
    ``CUSTOM``, ``VERTEX_AI``, ``NVIDIA_NIM``, ``LITELLM``, ``FIREWORKS``,
    ``TOGETHER_AI``, ``DEEP_SEEK``, ``TYPE_SAFE_AI``, ``PERPLEXITY``, or
    ``CLOUDFLARE``),
    while ``AGENT`` and ``EVALUATOR`` integrations connect customer-hosted
    HTTPS endpoints for agent replay and remote evaluation. The integration
    :class:`~arize.integrations.types.IntegrationType` selects the config shape.
    ``TYPE_SAFE_AI``, ``PERPLEXITY``, and ``CLOUDFLARE`` integrations are used
    only by Decision Judge evaluators.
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

        # Import at runtime to keep the module lazy-loaded
        from arize._generated import api_client as gen

        self._api = gen.IntegrationsApi(generated_client)
        self._spaces_api = gen.SpacesApi(generated_client)

    @prerelease_endpoint(key="integrations.list", stage=ReleaseStage.BETA)
    def list(
        self,
        *,
        integration_type: IntegrationType | None = None,
        provider: LlmIntegrationProvider | None = None,
        name: str | None = None,
        space: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        cursor: str | None = None,
    ) -> ListIntegrationsResponse:
        """List integrations the user has access to.

        By default, the list includes LLM and agent integrations, newest first.
        Pass ``IntegrationType.EVALUATOR`` to list evaluator integrations on
        an account with remote evaluators enabled.

        Pass ``LlmIntegrationProvider.AZURE_OPEN_AI`` as *provider* to list
        Azure OpenAI integrations. The Decision Judge providers
        (``TYPE_SAFE_AI``, ``PERPLEXITY``, and ``CLOUDFLARE``) also require
        an explicit provider filter.

        Args:
            integration_type: Optional filter to a single integration type
                (``LLM``, ``AGENT``, or ``EVALUATOR``).
            provider: Optional filter to ``LLM`` integrations of a single
                provider (for example ``LlmIntegrationProvider.CLOUDFLARE``).
                Implies the ``LLM`` type; combining it with any other
                *integration_type* returns a 400.
            name: Optional case-insensitive substring filter on the integration name.
            space: Optional space filter. If the value is a base64-encoded resource ID it is
                treated as a space ID; otherwise it is used as a case-insensitive
                substring filter on the space name.
            limit: Maximum number of integrations to return. The server may enforce
                an upper bound (max 100).
            cursor: Opaque pagination cursor from a previous response.

        Returns:
            A response object with the integrations and pagination information.

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/429).
        """
        resolved_space = _resolve_resource(space)
        kwargs: dict[str, Any] = {}
        if provider is not None:
            kwargs["provider"] = provider
        result = self._api.list_integrations(
            type=integration_type,
            space_id=resolved_space.id,
            space_name=resolved_space.name,
            name=name,
            limit=limit,
            cursor=cursor,
            **kwargs,
        )
        return ListIntegrationsResponse.model_validate(
            result, from_attributes=True
        )

    @prerelease_endpoint(key="integrations.get", stage=ReleaseStage.BETA)
    def get(
        self,
        *,
        integration: str,
        integration_type: IntegrationType | None = None,
        space: str | None = None,
    ) -> AgentIntegration | EvaluatorIntegration | LlmIntegration:
        """Get an integration by ID or name.

        Args:
            integration: Integration ID or name. If a name is provided,
                *integration_type* is used to resolve it (and *space* if given).
            integration_type: The integration type used to resolve
                *integration* by name. Required for names and optional for IDs.
            space: Optional space ID or name. This is only a visibility
                filter, not required to resolve a name.

        Returns:
            The concrete agent, evaluator, or LLM integration.

        Raises:
            NotFoundError: If *integration* is a name and *integration_type*
                is not provided, or the name cannot be resolved.
            ApiException: If the REST API
                returns an error response (e.g. 401/403/404/429).
        """
        integration_id = _find_integration_id(
            api=self._api,
            integration=integration,
            integration_type=integration_type,
            space=space,
        )
        result = self._api.get_integration(integration_id=integration_id)
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(key="integrations.test", stage=ReleaseStage.BETA)
    def test(
        self, *, integration: str, space: str, model: str
    ) -> TriggerIntegrationTestResponse:
        """Send a test request using an LLM integration's saved configuration.

        Args:
            integration: ID or name of the saved LLM integration.
            space: ID or name of the space in which to run the model.
            model: Provider model name (1 to 256 characters after trimming whitespace).

        Returns:
            The provider outcome. If the provider call fails, ``success`` is
            false and ``error_message`` describes the failure.

        Raises:
            IntegrationValidationError: If the space or model is invalid.
            AmbiguousNameError: If the space name matches multiple spaces.
            NotFoundError: If the space or integration name cannot be resolved.
            ApiException: If the REST API returns an error response.
        """
        if isinstance(model, str):
            model = model.strip()
        request = _validate_integration_input(
            TriggerIntegrationTestRequest, space_id=space, model=model
        )
        request.space_id = _find_space_id(self._spaces_api, space)
        integration_id = _find_integration_id(
            api=self._api,
            integration=integration,
            integration_type=IntegrationType.LLM,
            space=request.space_id,
        )
        return self._api.test_integration(
            integration_id=integration_id,
            trigger_integration_test_request=request,
        )

    @prerelease_endpoint(key="integrations.create", stage=ReleaseStage.BETA)
    def _create_llm(
        self,
        *,
        name: str,
        config: _CreateLlmProviderConfig,
        scopings: builtins.list[IntegrationScopingRequest] | None,
    ) -> LlmIntegration:
        from arize._generated import api_client as gen

        if isinstance(name, str) and not name.strip():
            raise IntegrationValidationError("name must not be blank.")
        if (
            isinstance(
                config,
                (
                    CreateAwsBedrockConfig,
                    CreateAzureOpenAiConfig,
                    CreateCustomConfig,
                    CreateNvidiaNimConfig,
                ),
            )
            and not config.is_default_models_enabled
            and not any(
                model_name.strip() for model_name in config.model_names or ()
            )
        ):
            raise IntegrationValidationError(
                "Provide at least one model name or enable default models."
            )

        body = _validate_integration_input(
            lambda: gen.CreateIntegrationRequest(
                actual_instance=gen.CreateLlmIntegrationRequest(
                    type=IntegrationType.LLM.value,
                    name=name,
                    scopings=scopings,
                    config=gen.CreateLlmConfig(actual_instance=config),
                )
            )
        )
        result = self._api.create_integration(create_integration_request=body)
        return unwrap_oneof(result)  # type: ignore[return-value]

    def create_openai_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        function_calling_enabled: bool | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create an OpenAI LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            function_calling_enabled: Whether to enable function calling.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateOpenAiConfig,
            provider=LlmIntegrationProvider.OPEN_AI.value,
            api_key=api_key,
            is_function_calling_enabled=function_calling_enabled,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_azure_openai_llm_integration(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        function_calling_enabled: bool | None = None,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create an Azure OpenAI LLM integration.

        Enable the default model catalog or supply at least one Azure OpenAI
        deployment name.

        Args:
            name: Integration name, unique per account and integration type.
            base_url: Azure OpenAI endpoint URL, such as
                ``https://my-resource.openai.azure.com``.
            api_key: Optional API key.
            headers: Additional request headers.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Azure OpenAI deployment names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateAzureOpenAiConfig,
            provider=LlmIntegrationProvider.AZURE_OPEN_AI.value,
            base_url=base_url,
            api_key=api_key,
            headers=headers,
            is_function_calling_enabled=function_calling_enabled,
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_anthropic_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str | None = None,
        function_calling_enabled: bool | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create an Anthropic LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            base_url: Optional endpoint URL.
            function_calling_enabled: Whether to enable function calling.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateAnthropicConfig,
            provider=LlmIntegrationProvider.ANTHROPIC.value,
            api_key=api_key,
            base_url=base_url,
            is_function_calling_enabled=function_calling_enabled,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_gemini_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        function_calling_enabled: bool | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a Gemini LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            function_calling_enabled: Whether to enable function calling.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateGeminiConfig,
            provider=LlmIntegrationProvider.GEMINI.value,
            api_key=api_key,
            is_function_calling_enabled=function_calling_enabled,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_aws_bedrock_llm_integration(
        self,
        *,
        name: str,
        auth: _BedrockAuthInput,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create an AWS Bedrock LLM integration.

        Enable the default model catalog or supply at least one model name.

        Args:
            name: Integration name, unique per account and integration type.
            auth: Bedrock authentication variant or its generated wrapper.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Custom model names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateAwsBedrockConfig,
            provider=LlmIntegrationProvider.AWS_BEDROCK.value,
            auth=_normalize_llm_auth(auth, LlmIntegrationProvider.AWS_BEDROCK),
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_custom_llm_integration(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None = None,
        auth: _CustomAuthInput | None = None,
        headers: dict[str, str] | None = None,
        function_calling_enabled: bool | None = None,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        client_certificate: CreateClientCertificateInput | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a custom LLM integration.

        Enable the default model catalog or supply at least one model name.

        Args:
            name: Integration name, unique per account and integration type.
            base_url: Endpoint URL.
            api_key: Optional API key.
            auth: Custom authentication variant or wrapper. Use auth or api_key.
            headers: Custom request headers.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Custom model names.
            client_certificate: TLS client certificate the endpoint requires
                (mTLS). Rejected material raises an ``ApiException`` whose
                body carries a ``code`` such as ``EXPIRED``.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        if api_key is not None and auth is not None:
            raise IntegrationValidationError("Provide either api_key or auth.")
        normalized_auth = (
            _normalize_llm_auth(auth, LlmIntegrationProvider.CUSTOM)
            if auth is not None
            else None
        )
        config = _validate_integration_input(
            CreateCustomConfig,
            provider=LlmIntegrationProvider.CUSTOM.value,
            base_url=base_url,
            api_key=api_key,
            auth=normalized_auth,
            headers=headers,
            is_function_calling_enabled=function_calling_enabled,
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
            client_certificate=client_certificate,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_vertex_ai_llm_integration(
        self,
        *,
        name: str,
        project_id: str,
        location: str,
        project_access_label: str,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a Vertex AI LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            project_id: GCP project ID.
            location: GCP region.
            project_access_label: Label used to verify project access.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateVertexAiConfig,
            provider=LlmIntegrationProvider.VERTEX_AI.value,
            project_id=project_id,
            location=location,
            project_access_label=project_access_label,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_nvidia_nim_llm_integration(
        self,
        *,
        name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        function_calling_enabled: bool | None = None,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create an NVIDIA NIM LLM integration.

        Enable the default model catalog or supply at least one model name.

        Args:
            name: Integration name, unique per account and integration type.
            base_url: Optional endpoint URL.
            api_key: Optional API key.
            headers: Custom request headers.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Custom model names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateNvidiaNimConfig,
            provider=LlmIntegrationProvider.NVIDIA_NIM.value,
            base_url=base_url,
            api_key=api_key,
            headers=headers,
            is_function_calling_enabled=function_calling_enabled,
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_litellm_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str,
        headers: dict[str, str] | None = None,
        function_calling_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a LiteLLM LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            base_url: Endpoint URL.
            headers: Custom request headers.
            function_calling_enabled: Whether to enable function calling.
            model_names: Custom model names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateLiteLlmConfig,
            provider=LlmIntegrationProvider.LITELLM.value,
            api_key=api_key,
            base_url=base_url,
            headers=headers,
            is_function_calling_enabled=function_calling_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_fireworks_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        function_calling_enabled: bool | None = None,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a Fireworks LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Custom model names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateFireworksConfig,
            provider=LlmIntegrationProvider.FIREWORKS.value,
            api_key=api_key,
            is_function_calling_enabled=function_calling_enabled,
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_together_ai_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        function_calling_enabled: bool | None = None,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a Together AI LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Custom model names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateTogetherAiConfig,
            provider=LlmIntegrationProvider.TOGETHER_AI.value,
            api_key=api_key,
            is_function_calling_enabled=function_calling_enabled,
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_deepseek_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        function_calling_enabled: bool | None = None,
        is_default_models_enabled: bool | None = None,
        model_names: builtins.list[str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a DeepSeek LLM integration.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Custom model names.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateDeepSeekConfig,
            provider=LlmIntegrationProvider.DEEP_SEEK.value,
            api_key=api_key,
            is_function_calling_enabled=function_calling_enabled,
            is_default_models_enabled=is_default_models_enabled,
            model_names=model_names,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_typesafe_ai_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a TypeSafe AI LLM integration.

        This provider is available for Decision Judge evaluators when enabled.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateTypeSafeAiConfig,
            provider=LlmIntegrationProvider.TYPE_SAFE_AI.value,
            api_key=api_key,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_perplexity_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a Perplexity LLM integration.

        This provider is available for Decision Judge evaluators when enabled.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreatePerplexityConfig,
            provider=LlmIntegrationProvider.PERPLEXITY.value,
            api_key=api_key,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    def create_cloudflare_llm_integration(
        self,
        *,
        name: str,
        api_key: str,
        account_id: str,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> LlmIntegration:
        """Create a Cloudflare LLM integration.

        This provider is available for Decision Judge evaluators when enabled.

        Args:
            name: Integration name, unique per account and integration type.
            api_key: Provider API key.
            account_id: 32-character Cloudflare account ID.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created LLM integration.

        Raises:
            IntegrationValidationError: If a provider input is invalid.
            ApiException: If the REST API returns an error response.
        """
        config = _validate_integration_input(
            CreateCloudflareConfig,
            provider=LlmIntegrationProvider.CLOUDFLARE.value,
            api_key=api_key,
            account_id=account_id,
        )
        return self._create_llm(name=name, config=config, scopings=scopings)

    @prerelease_endpoint(key="integrations.create", stage=ReleaseStage.BETA)
    def create_agent(
        self,
        *,
        name: str,
        endpoint: str,
        input_schema: dict[str, Any],
        description: str | None = None,
        headers: dict[str, str] | None = None,
        request_presets: builtins.list[CreateAgentRequestPresetInput]
        | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> AgentIntegration:
        """Create an agent integration.

        Agent integrations connect a customer-hosted agent exposed at an HTTPS
        endpoint.

        Args:
            name: Name unique among active agent and evaluator integrations in the account.
            endpoint: HTTPS endpoint URL Arize calls for replay. Validated
                server-side for SSRF (must resolve to a public address).
            input_schema: JSON Schema (Draft-07) the endpoint's request body
                conforms to.
            description: Optional human-readable description of the integration.
            headers: Optional custom headers to include in requests. Encrypted
                at rest and never returned in responses.
            request_presets: Optional initial named request presets.
            scopings: Visibility scoping rules. Defaults to account-wide if omitted.

        Returns:
            The created agent integration.

        Raises:
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/409/422/429).
        """
        from arize._generated import api_client as gen

        body = gen.CreateIntegrationRequest(
            actual_instance=gen.CreateAgentIntegrationRequest(
                type=IntegrationType.AGENT.value,
                name=name,
                description=description,
                scopings=scopings,
                config=gen.CreateAgentConfig(
                    endpoint=endpoint,
                    input_schema=input_schema,
                    headers=headers,
                    request_presets=request_presets,
                ),
            )
        )
        result = self._api.create_integration(create_integration_request=body)
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(key="integrations.create", stage=ReleaseStage.BETA)
    def create_evaluator(
        self,
        *,
        name: str,
        endpoint: str,
        input_schema: dict[str, Any],
        description: str | None = None,
        headers: dict[str, str] | None = None,
        scopings: builtins.list[IntegrationScopingRequest] | None = None,
    ) -> EvaluatorIntegration:
        """Register a customer-hosted endpoint for remote evaluation.

        Args:
            name: Name shared across active agent and evaluator integrations
                in the account. It must be unique within that group.
            endpoint: Public HTTPS URL for evaluation requests.
            input_schema: Draft-07 object schema for the request body.
            description: Optional human-readable description.
            headers: Custom headers to send to the endpoint. Reads expose
                only whether headers are configured.
            scopings: Visibility rules. Defaults to account-wide access.

        Returns:
            The created evaluator integration.

        Raises:
            IntegrationValidationError: If the request fields are invalid.
            ApiException: If the REST API rejects the request, including
                HTTP 403 when remote evaluators are disabled for the account.
        """
        config = _validate_integration_input(
            CreateEvaluatorIntegrationConfigInput,
            endpoint=endpoint,
            input_schema=input_schema,
            headers=headers,
        )
        request = _validate_integration_input(
            CreateEvaluatorIntegrationRequest,
            type=IntegrationType.EVALUATOR.value,
            name=name,
            description=description,
            scopings=scopings,
            config=config,
        )
        result = self._api.create_integration(
            create_integration_request=CreateIntegrationRequest(
                actual_instance=request
            )
        )
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(key="integrations.update", stage=ReleaseStage.BETA)
    def _patch_llm(
        self,
        *,
        integration: str,
        space: str | None,
        name: str | UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET,
        config: _LlmConfigPatch,
        provider: LlmIntegrationProvider,
    ) -> LlmIntegration:
        config_kwargs = {k: v for k, v in config.items() if is_provided(v)}
        envelope_kwargs: dict[str, Any] = {}
        if is_provided(name):
            envelope_kwargs["name"] = name
        if is_provided(scopings):
            envelope_kwargs["scopings"] = scopings

        if not envelope_kwargs and not config_kwargs:
            raise IntegrationValidationError(
                "At least one field must be provided to update the integration "
                "(name, scopings, or a config field)."
            )

        _validate_llm_update_fields(
            _LLM_PROVIDER_SPECS[provider],
            envelope_kwargs | config_kwargs,
        )
        _normalize_llm_auth_fields(config_kwargs, provider)
        body = _validate_integration_input(
            _build_llm_update_request, provider, config_kwargs, envelope_kwargs
        )

        integration_id = _find_integration_id(
            api=self._api,
            integration=integration,
            integration_type=IntegrationType.LLM,
            space=space,
        )
        result = self._api.update_integration(
            integration_id=integration_id,
            update_integration_request=body,
        )
        return unwrap_oneof(result)  # type: ignore[return-value]

    def update_openai_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update an OpenAI LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the OpenAI integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            function_calling_enabled: Whether to enable function calling.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "is_function_calling_enabled": function_calling_enabled,
            },
            provider=LlmIntegrationProvider.OPEN_AI,
        )

    def update_azure_openai_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        base_url: str | UNSET = _UNSET,
        api_key: str | None | UNSET = _UNSET,
        headers: dict[str, str] | None | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update an Azure OpenAI LLM integration.

        Omitted fields retain their stored values. Re-enter or clear stored
        credentials when changing the endpoint URL. The integration must retain
        at least one model source after the update.

        Args:
            integration: ID or name of the Azure OpenAI integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            base_url: Azure OpenAI endpoint URL. Required for older integrations
                that have no URL.
            api_key: Replacement API key. Pass None to clear.
            headers: Replacement request headers. Pass None to clear.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of Azure OpenAI deployment names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "base_url": base_url,
                "api_key": api_key,
                "headers": headers,
                "is_function_calling_enabled": function_calling_enabled,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.AZURE_OPEN_AI,
        )

    def update_anthropic_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        base_url: str | None | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update an Anthropic LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Anthropic integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            base_url: Endpoint URL. Pass None to use the provider default.
            function_calling_enabled: Whether to enable function calling.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "base_url": base_url,
                "is_function_calling_enabled": function_calling_enabled,
            },
            provider=LlmIntegrationProvider.ANTHROPIC,
        )

    def update_gemini_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a Gemini LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Gemini integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            function_calling_enabled: Whether to enable function calling.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "is_function_calling_enabled": function_calling_enabled,
            },
            provider=LlmIntegrationProvider.GEMINI,
        )

    def update_aws_bedrock_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        auth: _BedrockAuthInput | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update an AWS Bedrock LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the AWS Bedrock integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            auth: Bedrock authentication variant or wrapper. Replaces all stored auth.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of custom model names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "auth": auth,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.AWS_BEDROCK,
        )

    def update_custom_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        base_url: str | UNSET = _UNSET,
        api_key: str | None | UNSET = _UNSET,
        auth: _CustomAuthInput | UNSET = _UNSET,
        headers: dict[str, str] | None | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        client_certificate: UpdateClientCertificateInput
        | None
        | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a custom LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the custom integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            base_url: Endpoint URL.
            api_key: Replacement API key. Pass None to clear.
            auth: Custom authentication variant or wrapper. Replaces all stored auth.
                You can pass api_key=None with auth when replacing an API key.
                For default auth with an API key, set the key on the auth model.
            headers: Replacement request headers. Pass None to clear.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of custom model names.
            client_certificate: TLS client certificate for the endpoint
                (mTLS). Omit ``certificate_pem`` and ``private_key_pem`` to
                change only the scope flags. Pass None to delete the stored
                certificate.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "base_url": base_url,
                "api_key": api_key,
                "auth": auth,
                "headers": headers,
                "is_function_calling_enabled": function_calling_enabled,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
                "client_certificate": client_certificate,
            },
            provider=LlmIntegrationProvider.CUSTOM,
        )

    def update_vertex_ai_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        project_id: str | UNSET = _UNSET,
        location: str | UNSET = _UNSET,
        project_access_label: str | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a Vertex AI LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Vertex AI integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            project_id: GCP project ID.
            location: GCP region.
            project_access_label: Label used to verify project access.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "project_id": project_id,
                "location": location,
                "project_access_label": project_access_label,
            },
            provider=LlmIntegrationProvider.VERTEX_AI,
        )

    def update_nvidia_nim_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        base_url: str | None | UNSET = _UNSET,
        api_key: str | None | UNSET = _UNSET,
        headers: dict[str, str] | None | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update an NVIDIA NIM LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the NVIDIA NIM integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            base_url: Endpoint URL. Pass None to use the provider default.
            api_key: Replacement API key. Pass None to clear.
            headers: Replacement request headers. Pass None to clear.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of custom model names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "base_url": base_url,
                "api_key": api_key,
                "headers": headers,
                "is_function_calling_enabled": function_calling_enabled,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.NVIDIA_NIM,
        )

    def update_litellm_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        base_url: str | UNSET = _UNSET,
        headers: dict[str, str] | None | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a LiteLLM LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the LiteLLM integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            base_url: Endpoint URL.
            headers: Replacement request headers. Pass None to clear.
            function_calling_enabled: Whether to enable function calling.
            model_names: Replacement list of custom model names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "base_url": base_url,
                "headers": headers,
                "is_function_calling_enabled": function_calling_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.LITELLM,
        )

    def update_fireworks_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a Fireworks LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Fireworks integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of custom model names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "is_function_calling_enabled": function_calling_enabled,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.FIREWORKS,
        )

    def update_together_ai_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a Together AI LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Together AI integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of custom model names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "is_function_calling_enabled": function_calling_enabled,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.TOGETHER_AI,
        )

    def update_deepseek_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        function_calling_enabled: bool | UNSET = _UNSET,
        is_default_models_enabled: bool | UNSET = _UNSET,
        model_names: builtins.list[str] | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a DeepSeek LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the DeepSeek integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            function_calling_enabled: Whether to enable function calling.
            is_default_models_enabled: Whether to enable the default model catalog.
            model_names: Replacement list of custom model names.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "is_function_calling_enabled": function_calling_enabled,
                "is_default_models_enabled": is_default_models_enabled,
                "model_names": model_names,
            },
            provider=LlmIntegrationProvider.DEEP_SEEK,
        )

    def update_typesafe_ai_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a TypeSafe AI LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the TypeSafe AI integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
            },
            provider=LlmIntegrationProvider.TYPE_SAFE_AI,
        )

    def update_perplexity_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a Perplexity LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Perplexity integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
            },
            provider=LlmIntegrationProvider.PERPLEXITY,
        )

    def update_cloudflare_llm_integration(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        api_key: str | UNSET = _UNSET,
        account_id: str | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> LlmIntegration:
        """Update a Cloudflare LLM integration.

        Omitted fields retain their stored values.

        Args:
            integration: ID or name of the Cloudflare integration.
            space: Optional space ID or name for visibility when resolving a name.
            name: New integration name.
            api_key: Replacement API key.
            account_id: 32-character Cloudflare account ID.
            scopings: Replacement visibility rules.

        Returns:
            The updated LLM integration.

        Raises:
            IntegrationValidationError: If no fields are supplied or a provider input is invalid.
            ApiException: If the REST API rejects the update, including a provider mismatch.
        """
        return self._patch_llm(
            integration=integration,
            space=space,
            name=name,
            scopings=scopings,
            config={
                "api_key": api_key,
                "account_id": account_id,
            },
            provider=LlmIntegrationProvider.CLOUDFLARE,
        )

    @prerelease_endpoint(key="integrations.update", stage=ReleaseStage.BETA)
    def update_agent(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        description: str | None | UNSET = _UNSET,
        endpoint: str | UNSET = _UNSET,
        input_schema: dict[str, Any] | UNSET = _UNSET,
        headers: dict[str, str] | None | UNSET = _UNSET,
        request_presets: builtins.list[UpdateAgentRequestPresetInput]
        | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> AgentIntegration:
        """Update an agent integration by ID or name.

        At least one updatable field must be provided.
        Only the fields you pass are sent to the server; omitted fields are
        left unchanged. Collection fields (``headers``, ``request_presets``,
        ``scopings``) replace the existing values when provided. To clear
        nullable fields (``description``, ``headers``), pass ``None``.

        Args:
            integration: Integration ID or name. If a name is provided, it is
                resolved using the ``AGENT`` type (and *space* if given).
            space: Optional space ID or name used to filter a name lookup.
            name: New name, unique among active agent and evaluator integrations.
            description: New description. Pass ``None`` to clear.
            endpoint: New HTTPS endpoint URL.
            input_schema: New JSON Schema for the request payload shape.
            headers: Replacement custom headers. Pass ``None`` (or ``{}``) to
                clear all headers.
            request_presets: Replacement request presets, matched by ``name``.
            scopings: Replacement visibility scoping rules (replaces all existing).

        Returns:
            The updated agent integration.

        Raises:
            IntegrationValidationError: If no updatable field is provided.
            ApiException: If the REST API
                returns an error response (e.g. 400/401/403/404/409/422/429).
        """
        from arize._generated import api_client as gen

        config_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("endpoint", endpoint),
                ("input_schema", input_schema),
                ("headers", headers),
                ("request_presets", request_presets),
            )
            if is_provided(v)
        }
        envelope_kwargs: dict[str, Any] = {"type": IntegrationType.AGENT.value}
        if is_provided(name):
            envelope_kwargs["name"] = name
        if is_provided(description):
            envelope_kwargs["description"] = description
        if is_provided(scopings):
            envelope_kwargs["scopings"] = scopings
        if config_kwargs:
            envelope_kwargs["config"] = gen.UpdateAgentConfig(**config_kwargs)

        # The API rejects type-only PATCHes; reject empty updates locally so
        # callers get a clear error instead of an opaque 422.
        if (
            not is_provided(name)
            and not is_provided(description)
            and not is_provided(scopings)
            and not config_kwargs
        ):
            raise IntegrationValidationError(
                "At least one field must be provided to update the "
                "integration (name, description, scopings, or a config field)."
            )

        integration_id = _find_integration_id(
            api=self._api,
            integration=integration,
            integration_type=IntegrationType.AGENT,
            space=space,
        )
        body = gen.UpdateIntegrationRequest(
            actual_instance=gen.UpdateAgentIntegrationRequest(**envelope_kwargs)
        )
        result = self._api.update_integration(
            integration_id=integration_id,
            update_integration_request=body,
        )
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(key="integrations.update", stage=ReleaseStage.BETA)
    def update_evaluator(
        self,
        *,
        integration: str,
        space: str | None = None,
        name: str | UNSET = _UNSET,
        description: str | None | UNSET = _UNSET,
        endpoint: str | UNSET = _UNSET,
        input_schema: dict[str, Any] | UNSET = _UNSET,
        headers: dict[str, str] | None | UNSET = _UNSET,
        scopings: builtins.list[IntegrationScopingRequest] | UNSET = _UNSET,
    ) -> EvaluatorIntegration:
        """Update the supplied fields of an evaluator integration.

        Args:
            integration: Evaluator integration ID or name.
            space: Optional space ID or name used to filter a name lookup.
            name: New name, unique among active agent and evaluator integrations.
            description: New description. Pass ``None`` to clear it.
            endpoint: New public HTTPS URL for evaluation requests.
            input_schema: Replacement Draft-07 object schema for the request body.
            headers: Replacement header map. Omitting it preserves the stored
                headers. Pass ``None`` or ``{}`` to clear them.
            scopings: Replacement visibility rules. Pass an empty list for
                account-wide access.

        Returns:
            The updated evaluator integration.

        Raises:
            IntegrationValidationError: If no field is provided or a field is invalid.
            NotFoundError: If the integration name cannot be resolved.
            ApiException: If the REST API returns an error response.
        """
        fields: dict[str, Any] = {
            key: value
            for key, value in (
                ("name", name),
                ("description", description),
                ("scopings", scopings),
            )
            if is_provided(value)
        }
        config: dict[str, Any] = {
            key: value
            for key, value in (
                ("endpoint", endpoint),
                ("input_schema", input_schema),
                ("headers", headers),
            )
            if is_provided(value)
        }
        for field, value in (fields | config).items():
            if value is None and field not in {"description", "headers"}:
                raise IntegrationValidationError(f"{field} cannot be null.")
        if config:
            fields["config"] = _validate_integration_input(
                UpdateEvaluatorIntegrationConfigInput, **config
            )
        if not fields:
            raise IntegrationValidationError(
                "At least one field must be provided to update the integration."
            )
        request = _validate_integration_input(
            UpdateEvaluatorIntegrationRequest,
            type=IntegrationType.EVALUATOR.value,
            **fields,
        )
        integration_id = _find_integration_id(
            api=self._api,
            integration=integration,
            integration_type=IntegrationType.EVALUATOR,
            space=space,
        )
        result = self._api.update_integration(
            integration_id=integration_id,
            update_integration_request=UpdateIntegrationRequest(
                actual_instance=request
            ),
        )
        return unwrap_oneof(result)  # type: ignore[return-value]

    @prerelease_endpoint(key="integrations.delete", stage=ReleaseStage.BETA)
    def delete(
        self,
        *,
        integration: str,
        integration_type: IntegrationType | None = None,
        space: str | None = None,
    ) -> None:
        """Delete an integration by ID or name.

        This operation is irreversible.

        Args:
            integration: Integration ID or name. If a name is provided,
                *integration_type* is used to resolve it (and *space* if given).
            integration_type: The integration type used to resolve
                *integration* by name. Required for names and optional for IDs.
            space: Optional space ID or name. This is only a visibility
                filter, not required to resolve a name.

        Returns:
            This method returns None on success (common empty 204 response).

        Raises:
            NotFoundError: If *integration* is a name and *integration_type*
                is not provided, or the name cannot be resolved.
            ApiException: If the REST API
                returns an error response (e.g. 401/403/404/429).
        """
        integration_id = _find_integration_id(
            api=self._api,
            integration=integration,
            integration_type=integration_type,
            space=space,
        )
        self._api.delete_integration(integration_id=integration_id)
