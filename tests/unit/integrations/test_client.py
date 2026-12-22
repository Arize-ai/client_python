"""Unit tests for src/arize/integrations/client.py."""

from __future__ import annotations

from traceback import format_exception
from typing import Any
from unittest.mock import Mock, create_autospec, patch

import pytest
from pydantic import ValidationError

from arize._generated import api_client as gen
from arize._generated.api_client import IntegrationsApi
from arize.integrations.client import IntegrationsClient
from arize.integrations.types import (
    IntegrationType,
    IntegrationValidationError,
    ListIntegrationsResponse,
    LlmIntegrationProvider,
)
from arize.utils.resolve import NotFoundError
from arize.utils.unset import _UNSET

# Base64 ID that decodes to "Integration:123" — passes is_resource_id()
_INTEGRATION_ID = "SW50ZWdyYXRpb246MTIz"


@pytest.fixture
def mock_api() -> Mock:
    """Provide a mock IntegrationsApi instance."""
    return create_autospec(IntegrationsApi, instance=True)


@pytest.fixture
def integrations_client(
    mock_sdk_config: Mock, mock_api: Mock
) -> IntegrationsClient:
    """Provide an IntegrationsClient with mocked internals."""
    with patch(
        "arize._generated.api_client.IntegrationsApi", return_value=mock_api
    ):
        return IntegrationsClient(
            sdk_config=mock_sdk_config,
            generated_client=Mock(),
        )


@pytest.mark.unit
def test_stable_operations_do_not_warn(
    integrations_client: IntegrationsClient, mock_api: Mock
) -> None:
    """All unified integration operations are stable across integration types."""
    mock_api.list_integrations.return_value = gen.ListIntegrationsResponse(
        integrations=[], pagination=gen.IntegrationPagination(has_more=False)
    )
    with (
        patch("arize.pre_releases._WARNED", set()),
        patch("arize.pre_releases.logger.warning") as warn,
    ):
        integrations_client.list()
        integrations_client.get(integration=_INTEGRATION_ID)
        integrations_client.test(
            integration=_INTEGRATION_ID, space="U3BhY2U6MTIz", model="model"
        )
        integrations_client.create_openai_llm_integration(
            name="Model", api_key="test-key"
        )
        integrations_client.update_openai_llm_integration(
            integration=_INTEGRATION_ID, name="Updated"
        )
        integrations_client.create_agent(
            name="Agent", endpoint="https://example.com/agent", input_schema={}
        )
        integrations_client.update_agent(
            integration=_INTEGRATION_ID, name="Updated"
        )
        integrations_client.create_evaluator(
            name="Judge", endpoint="https://example.com/score", input_schema={}
        )
        integrations_client.update_evaluator(
            integration=_INTEGRATION_ID, name="Updated"
        )
        integrations_client.delete(integration=_INTEGRATION_ID)
    warn.assert_not_called()


@pytest.mark.unit
class TestIntegrationsClientInit:
    """Tests for IntegrationsClient.__init__()."""

    def test_stores_sdk_config(
        self, mock_sdk_config: Mock, mock_api: Mock
    ) -> None:
        """Constructor should store sdk_config on the instance."""
        with patch(
            "arize._generated.api_client.IntegrationsApi",
            return_value=mock_api,
        ):
            client = IntegrationsClient(
                sdk_config=mock_sdk_config,
                generated_client=Mock(),
            )
        assert client._sdk_config is mock_sdk_config

    def test_creates_api_with_generated_client(
        self, mock_sdk_config: Mock
    ) -> None:
        """Constructor should pass generated_client to IntegrationsApi."""
        mock_generated_client = Mock()
        with patch(
            "arize._generated.api_client.IntegrationsApi"
        ) as mock_api_cls:
            IntegrationsClient(
                sdk_config=mock_sdk_config,
                generated_client=mock_generated_client,
            )
        mock_api_cls.assert_called_once_with(mock_generated_client)


@pytest.mark.unit
class TestIntegrationsClientList:
    """Tests for IntegrationsClient.list()."""

    @pytest.fixture(autouse=True)
    def _bypass_model_validate(self) -> None:
        with patch.object(
            ListIntegrationsResponse,
            "model_validate",
            side_effect=lambda v, **kw: v,
        ):
            yield

    def test_list_with_space_id(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """list() should resolve a base64 resource ID space value to space_id."""
        integrations_client.list(
            integration_type=IntegrationType.LLM,
            name="my-integration",
            space="U3BhY2U6OTA1MDoxSmtS",
            limit=25,
            cursor="cursor-xyz",
        )

        mock_api.list_integrations.assert_called_once_with(
            type=IntegrationType.LLM,
            space_id="U3BhY2U6OTA1MDoxSmtS",
            space_name=None,
            name="my-integration",
            limit=25,
            cursor="cursor-xyz",
        )

    def test_list_with_space_name(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """list() should resolve a non-prefixed space value to space_name."""
        integrations_client.list(
            integration_type=IntegrationType.AGENT,
            space="my-space",
        )

        mock_api.list_integrations.assert_called_once_with(
            type=IntegrationType.AGENT,
            space_id=None,
            space_name="my-space",
            name=None,
            limit=50,
            cursor=None,
        )

    def test_list_defaults(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """list() with no arguments should request all types (type=None)."""
        integrations_client.list()

        mock_api.list_integrations.assert_called_once_with(
            type=None,
            space_id=None,
            space_name=None,
            name=None,
            limit=50,
            cursor=None,
        )

    def test_list_forwards_provider(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """list(provider=...) should forward the provider filter."""
        integrations_client.list(provider=gen.LlmIntegrationProvider.CLOUDFLARE)

        mock_api.list_integrations.assert_called_once_with(
            type=None,
            space_id=None,
            space_name=None,
            name=None,
            limit=50,
            cursor=None,
            provider=gen.LlmIntegrationProvider.CLOUDFLARE,
        )

    def test_list_returns_wrapped_response(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """list() should propagate the (bypassed) validated response."""
        expected = Mock()
        mock_api.list_integrations.return_value = expected

        result = integrations_client.list(integration_type=IntegrationType.LLM)

        assert result is expected


@pytest.mark.unit
class TestIntegrationsClientGet:
    """Tests for IntegrationsClient.get()."""

    def test_get_calls_api_with_integration_id(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """get() by ID should not require a type and skip resolution."""
        integrations_client.get(integration=_INTEGRATION_ID)

        mock_api.get_integration.assert_called_once_with(
            integration_id=_INTEGRATION_ID
        )
        mock_api.list_integrations.assert_not_called()

    def test_get_by_name_without_type_raises(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """get() by name should require integration_type to resolve."""
        with pytest.raises(NotFoundError, match="integration_type"):
            integrations_client.get(integration="my-integration")

        mock_api.list_integrations.assert_not_called()
        mock_api.get_integration.assert_not_called()

    def test_get_unwraps_response(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """get() should unwrap the oneOf response to its actual_instance."""
        expected = Mock()
        mock_api.get_integration.return_value.actual_instance = expected

        result = integrations_client.get(
            integration=_INTEGRATION_ID, integration_type=IntegrationType.AGENT
        )

        assert result is expected

    def test_get_resolves_name_without_space(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """get() should resolve a name using type alone (space not required).

        Integration names are unique per ``(account, type)``, so ``type`` is
        sufficient to resolve a name to an ID; ``space`` is only a visibility
        filter.
        """
        match = Mock()
        match.actual_instance.name = "my-integration"
        match.actual_instance.id = _INTEGRATION_ID
        mock_api.list_integrations.return_value.integrations = [match]
        mock_api.list_integrations.return_value.pagination.next_cursor = None

        integrations_client.get(
            integration="my-integration",
            integration_type=IntegrationType.LLM,
        )

        # Resolution lists by type with no space filter, then fetches by ID.
        mock_api.list_integrations.assert_called_once_with(
            type=IntegrationType.LLM,
            space_id=None,
            space_name=None,
            name="my-integration",
            limit=100,
            cursor=None,
        )
        mock_api.get_integration.assert_called_once_with(
            integration_id=_INTEGRATION_ID
        )


@pytest.mark.unit
class TestIntegrationsClientCreateAgent:
    """Tests for IntegrationsClient.create_agent()."""

    def test_create_agent_builds_request(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """create_agent() should build the agent config and request."""
        schema = {"type": "object"}
        with (
            patch(
                "arize._generated.api_client.CreateAgentConfig"
            ) as mock_cfg_cls,
            patch(
                "arize._generated.api_client.CreateAgentIntegrationRequest"
            ) as mock_req_cls,
            patch(
                "arize._generated.api_client.CreateIntegrationRequest"
            ) as mock_env_cls,
        ):
            integrations_client.create_agent(
                name="My Agent",
                endpoint="https://agent.example.com/run",
                input_schema=schema,
                description="desc",
                headers={"x-key": "v"},
            )

        mock_cfg_cls.assert_called_once_with(
            endpoint="https://agent.example.com/run",
            input_schema=schema,
            headers={"x-key": "v"},
            request_presets=None,
        )
        mock_req_cls.assert_called_once_with(
            type="AGENT",
            name="My Agent",
            description="desc",
            scopings=None,
            config=mock_cfg_cls.return_value,
        )
        mock_env_cls.assert_called_once_with(
            actual_instance=mock_req_cls.return_value
        )
        mock_api.create_integration.assert_called_once_with(
            create_integration_request=mock_env_cls.return_value
        )

    def test_create_agent_unwraps_response(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """create_agent() should unwrap the oneOf response."""
        expected = Mock()
        mock_api.create_integration.return_value.actual_instance = expected

        with (
            patch("arize._generated.api_client.CreateAgentConfig"),
            patch("arize._generated.api_client.CreateAgentIntegrationRequest"),
            patch("arize._generated.api_client.CreateIntegrationRequest"),
        ):
            result = integrations_client.create_agent(
                name="n",
                endpoint="https://x",
                input_schema={"type": "object"},
            )

        assert result is expected


@pytest.mark.unit
class TestProviderLlmIntegrations:
    """Verify provider-specific requests at the API boundary."""

    @pytest.mark.parametrize(
        ("provider_name", "provider", "expected_config"),
        [
            (
                "openai",
                "OPEN_AI",
                {"api_key": "key", "is_function_calling_enabled": False},
            ),
            (
                "azure_openai",
                "AZURE_OPEN_AI",
                {
                    "base_url": "https://resource.openai.azure.com",
                    "api_key": "azure-key",
                    "headers": {"X-Custom": "header-value"},
                    "is_function_calling_enabled": False,
                    "is_default_models_enabled": False,
                    "model_names": ["my-deployment"],
                },
            ),
            (
                "anthropic",
                "ANTHROPIC",
                {
                    "api_key": "key",
                    "base_url": "https://example.com/v1",
                    "is_function_calling_enabled": True,
                },
            ),
            (
                "gemini",
                "GEMINI",
                {"api_key": "key", "is_function_calling_enabled": False},
            ),
            (
                "aws_bedrock",
                "AWS_BEDROCK",
                {
                    "auth": {
                        "auth_type": "DEFAULT",
                        "role_arn": "arn:aws:iam::123456789012:role/bedrock",
                        "external_id": "integration-external-id",
                        "base_url": "https://bedrock.example.com",
                    },
                    "is_default_models_enabled": False,
                    "model_names": ["bedrock-model"],
                },
            ),
            (
                "custom",
                "CUSTOM",
                {
                    "base_url": "https://example.com/v1",
                    "auth": {
                        "auth_type": "OAUTH2_CLIENT_CREDENTIALS",
                        "token_url": "https://example.com/oauth/token",
                        "client_id": "example-client",
                        "client_secret": "example-secret",
                        "scopes": "read write",
                        "audience": "https://example.com",
                    },
                    "headers": {"X-Custom": "custom-header"},
                    "is_function_calling_enabled": True,
                    "is_default_models_enabled": True,
                    "model_names": ["custom-model"],
                },
            ),
            (
                "vertex_ai",
                "VERTEX_AI",
                {
                    "project_id": "project",
                    "location": "us-east1",
                    "project_access_label": "label",
                },
            ),
            (
                "nvidia_nim",
                "NVIDIA_NIM",
                {
                    "base_url": "https://example.com/v1",
                    "api_key": "nim-key",
                    "headers": {"X-Nim": "nim-header"},
                    "is_function_calling_enabled": False,
                    "is_default_models_enabled": False,
                    "model_names": ["nim-model"],
                },
            ),
            (
                "litellm",
                "LITELLM",
                {
                    "base_url": "https://example.com/v1",
                    "api_key": "litellm-key",
                    "headers": {"X-LiteLLM": "proxy-header"},
                    "is_function_calling_enabled": True,
                    "model_names": ["litellm-model"],
                },
            ),
            (
                "fireworks",
                "FIREWORKS",
                {
                    "api_key": "fireworks-key",
                    "is_function_calling_enabled": False,
                    "is_default_models_enabled": True,
                    "model_names": ["fireworks-model"],
                },
            ),
            (
                "together_ai",
                "TOGETHER_AI",
                {
                    "api_key": "together-key",
                    "is_function_calling_enabled": True,
                    "is_default_models_enabled": False,
                    "model_names": ["together-model"],
                },
            ),
            (
                "deepseek",
                "DEEP_SEEK",
                {
                    "api_key": "deepseek-key",
                    "is_function_calling_enabled": False,
                    "is_default_models_enabled": True,
                    "model_names": ["deepseek-model"],
                },
            ),
            ("typesafe_ai", "TYPE_SAFE_AI", {"api_key": "typesafe-key"}),
            ("perplexity", "PERPLEXITY", {"api_key": "perplexity-key"}),
            (
                "cloudflare",
                "CLOUDFLARE",
                {"api_key": "cloudflare-key", "account_id": "a" * 32},
            ),
        ],
    )
    def test_provider_requests(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        provider_name: str,
        provider: str,
        expected_config: dict[str, Any],
    ) -> None:
        """Assert every provider field and the envelope for create and update."""
        create = getattr(
            integrations_client, f"create_{provider_name}_llm_integration"
        )
        update = getattr(
            integrations_client, f"update_{provider_name}_llm_integration"
        )
        options = expected_config.copy()
        if "is_function_calling_enabled" in options:
            options["function_calling_enabled"] = options.pop(
                "is_function_calling_enabled"
            )
        if provider == "AWS_BEDROCK":
            options["auth"] = gen.CreateAwsBedrockDefaultAuth(**options["auth"])
        if provider == "CUSTOM":
            options["auth"] = gen.CreateCustomOauth2ClientCredentialsAuth(
                **options["auth"]
            )
        scope = {
            "organization_id": "T3JnYW5pemF0aW9uOjEyMw==",
            "space_id": "U3BhY2U6NDU2",
        }
        scopings = [gen.IntegrationScopingRequest(**scope)]

        create(name="Integration", scopings=scopings, **options)
        update(
            integration=_INTEGRATION_ID,
            name="Renamed",
            scopings=scopings,
            **options,
        )

        created = mock_api.create_integration.call_args.kwargs[
            "create_integration_request"
        ]
        updated = mock_api.update_integration.call_args.kwargs
        assert created.to_dict() == {
            "type": "LLM",
            "name": "Integration",
            "scopings": [scope],
            "config": {"provider": provider, **expected_config},
        }
        assert updated["integration_id"] == _INTEGRATION_ID
        assert updated["update_integration_request"].to_dict() == {
            "type": "LLM",
            "name": "Renamed",
            "scopings": [scope],
            "config": {"provider": provider, **expected_config},
        }

    @pytest.mark.parametrize(
        ("auth", "expected_auth"),
        [
            (
                gen.CreateAwsBedrockBearerTokenAuth(
                    auth_type="BEARER_TOKEN", api_key="oauth-token"
                ),
                {"auth_type": "BEARER_TOKEN", "api_key": "oauth-token"},
            ),
            (
                gen.CreateAwsBedrockProxyWithHeadersAuth(
                    auth_type="PROXY_WITH_HEADERS",
                    base_url="https://proxy.example.com",
                    headers={"x-api": "v"},
                ),
                {
                    "auth_type": "PROXY_WITH_HEADERS",
                    "base_url": "https://proxy.example.com",
                    "headers": {"x-api": "v"},
                },
            ),
        ],
    )
    def test_create_bedrock_additional_auth_modes(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        auth: gen.CreateAwsBedrockBearerTokenAuth
        | gen.CreateAwsBedrockProxyWithHeadersAuth,
        expected_auth: dict[str, Any],
    ) -> None:
        """Preserve each Bedrock auth variant on the wire."""
        integrations_client.create_aws_bedrock_llm_integration(
            name="Bedrock", auth=auth, model_names=["anthropic.claude"]
        )

        request = mock_api.create_integration.call_args.kwargs[
            "create_integration_request"
        ]
        assert request.to_dict() == {
            "type": "LLM",
            "name": "Bedrock",
            "config": {
                "provider": "AWS_BEDROCK",
                "auth": expected_auth,
                "model_names": ["anthropic.claude"],
            },
        }

    def test_create_cloudflare_rejects_malformed_account_id(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """A malformed account ID is rejected before sending the request."""
        with pytest.raises(IntegrationValidationError, match="account_id"):
            integrations_client.create_cloudflare_llm_integration(
                name="Cloudflare", api_key="cf-token", account_id="short"
            )

        mock_api.create_integration.assert_not_called()

    def test_create_openai_unwraps_response(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Return the concrete integration from the generated response."""
        expected = gen.LlmIntegration(
            id=_INTEGRATION_ID, type="LLM", name="OpenAI"
        )
        mock_api.create_integration.return_value = gen.Integration(
            actual_instance=expected
        )

        result = integrations_client.create_openai_llm_integration(
            name="OpenAI", api_key="token"
        )

        assert result is expected

    def test_create_azure_openai_accepts_default_models_without_credentials(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Create can use the default catalog and omit optional credentials."""
        integrations_client.create_azure_openai_llm_integration(
            name="Azure OpenAI",
            base_url="https://resource.openai.azure.com",
            is_default_models_enabled=True,
        )

        request = mock_api.create_integration.call_args.kwargs[
            "create_integration_request"
        ]
        assert request.to_dict() == {
            "type": "LLM",
            "name": "Azure OpenAI",
            "config": {
                "provider": "AZURE_OPEN_AI",
                "base_url": "https://resource.openai.azure.com",
                "is_default_models_enabled": True,
            },
        }

    def test_create_azure_openai_requires_a_model_source(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Whitespace-only deployment names do not satisfy the requirement."""
        with pytest.raises(
            IntegrationValidationError, match="at least one model"
        ):
            integrations_client.create_azure_openai_llm_integration(
                name="Azure OpenAI",
                base_url="https://resource.openai.azure.com",
                model_names=[" "],
            )

        mock_api.create_integration.assert_not_called()

    def test_update_openai_metadata(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """A metadata-only update includes the provider and allows empty scopes."""
        expected = gen.LlmIntegration(
            id=_INTEGRATION_ID, type="LLM", name="Renamed", scopings=[]
        )
        mock_api.update_integration.return_value = gen.Integration(
            actual_instance=expected
        )

        result = integrations_client.update_openai_llm_integration(
            integration=_INTEGRATION_ID, name="Renamed", scopings=[]
        )

        request = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert request.to_dict() == {
            "type": "LLM",
            "name": "Renamed",
            "scopings": [],
            "config": {"provider": "OPEN_AI"},
        }
        assert result is expected

    def test_custom_requests_accept_top_level_key(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Custom supports a top-level key as an alternative to auth."""
        integrations_client.create_custom_llm_integration(
            name="Custom",
            base_url="https://example.com/v1",
            api_key="custom-key",
            model_names=["custom-model"],
        )
        integrations_client.update_custom_llm_integration(
            integration=_INTEGRATION_ID, api_key="rotated-key"
        )
        created = mock_api.create_integration.call_args.kwargs[
            "create_integration_request"
        ]
        updated = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert created.to_dict() == {
            "type": "LLM",
            "name": "Custom",
            "config": {
                "provider": "CUSTOM",
                "base_url": "https://example.com/v1",
                "api_key": "custom-key",
                "model_names": ["custom-model"],
            },
        }
        assert updated.to_dict() == {
            "type": "LLM",
            "config": {"provider": "CUSTOM", "api_key": "rotated-key"},
        }

    @pytest.mark.parametrize(
        "provider",
        [
            "openai",
            "anthropic",
            "gemini",
            "litellm",
            "fireworks",
            "together_ai",
            "deepseek",
            "typesafe_ai",
            "perplexity",
            "cloudflare",
        ],
    )
    @pytest.mark.parametrize("api_key", [None, "", " \t"])
    def test_rejects_clearing_required_api_key(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        provider: str,
        api_key: str | None,
    ) -> None:
        """Both operations reject missing or blank credentials before I/O."""
        create = getattr(
            integrations_client, f"create_{provider}_llm_integration"
        )
        update = getattr(
            integrations_client, f"update_{provider}_llm_integration"
        )
        create_options = {"api_key": api_key}
        if provider == "litellm":
            create_options["base_url"] = "https://example.com/v1"
        if provider == "cloudflare":
            create_options["account_id"] = "a" * 32

        with pytest.raises(IntegrationValidationError, match="api_key"):
            create(name="Integration", **create_options)
        with pytest.raises(IntegrationValidationError, match="api_key"):
            update(integration=_INTEGRATION_ID, api_key=api_key)
        mock_api.create_integration.assert_not_called()
        mock_api.update_integration.assert_not_called()

    @pytest.mark.parametrize(
        ("provider", "create_options", "field"),
        [
            (
                "custom",
                {"base_url": "https://example.com", "model_names": ["model"]},
                "api_key",
            ),
            ("nvidia_nim", {"model_names": ["model"]}, "api_key"),
            ("nvidia_nim", {"model_names": ["model"]}, "base_url"),
            ("azure_openai", {"model_names": ["deployment"]}, "base_url"),
            ("anthropic", {"api_key": "key"}, "base_url"),
            (
                "custom",
                {"model_names": ["model"]},
                "base_url",
            ),
            ("litellm", {"api_key": "key"}, "base_url"),
            (
                "vertex_ai",
                {"location": "us-west1", "project_access_label": "access"},
                "project_id",
            ),
        ],
    )
    def test_rejects_blank_strings(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        provider: str,
        create_options: dict[str, Any],
        field: str,
    ) -> None:
        """Blank strings cannot act as defaults or explicit clears."""
        create = getattr(
            integrations_client, f"create_{provider}_llm_integration"
        )
        update = getattr(
            integrations_client, f"update_{provider}_llm_integration"
        )
        blank_field = {field: " \t"}
        with pytest.raises(IntegrationValidationError, match=field):
            create(name="Integration", **(create_options | blank_field))
        with pytest.raises(IntegrationValidationError, match=field):
            update(integration=_INTEGRATION_ID, **blank_field)
        mock_api.create_integration.assert_not_called()
        mock_api.update_integration.assert_not_called()

    @pytest.mark.parametrize("method", ["create", "update"])
    def test_rejects_empty_auth_wrappers(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        method: str,
    ) -> None:
        """A generated auth wrapper must wrap a concrete variant."""
        call = getattr(
            integrations_client, f"{method}_aws_bedrock_llm_integration"
        )
        request = (
            {"name": "AWS Bedrock"}
            if method == "create"
            else {"integration": _INTEGRATION_ID}
        )
        with pytest.raises(IntegrationValidationError, match="auth"):
            call(
                **request,
                model_names=["bedrock-model"],
                auth=gen.CreateAwsBedrockAuth(),
            )
        mock_api.create_integration.assert_not_called()
        mock_api.update_integration.assert_not_called()

    def test_nested_auth_rejects_blank_credentials(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """The SDK checks auth models constructed without Pydantic validation."""
        auth = gen.CreateAwsBedrockBearerTokenAuth.model_construct(
            auth_type="BEARER_TOKEN", api_key=" \t"
        )
        with pytest.raises(IntegrationValidationError, match=r"auth\.api_key"):
            integrations_client.create_aws_bedrock_llm_integration(
                name="Bedrock", auth=auth, model_names=["bedrock-model"]
            )
        with pytest.raises(IntegrationValidationError, match=r"auth\.api_key"):
            integrations_client.update_aws_bedrock_llm_integration(
                integration=_INTEGRATION_ID, auth=auth
            )
        mock_api.create_integration.assert_not_called()
        mock_api.update_integration.assert_not_called()

    @pytest.mark.parametrize(
        ("provider", "auth", "options", "expected_auth"),
        [
            (
                "aws_bedrock",
                gen.CreateCustomDefaultAuth(auth_type="DEFAULT"),
                {},
                "AWS Bedrock",
            ),
            (
                "custom",
                gen.CreateAwsBedrockDefaultAuth(
                    auth_type="DEFAULT", role_arn="arn:aws:iam::123:role/test"
                ),
                {"base_url": "https://example.com"},
                "Custom",
            ),
        ],
    )
    def test_rejects_auth_for_different_provider(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        provider: str,
        auth: gen.CreateAwsBedrockDefaultAuth | gen.CreateCustomDefaultAuth,
        options: dict[str, str],
        expected_auth: str,
    ) -> None:
        """Create and update require auth for the selected provider."""
        create = getattr(
            integrations_client, f"create_{provider}_llm_integration"
        )
        update = getattr(
            integrations_client, f"update_{provider}_llm_integration"
        )
        with pytest.raises(
            IntegrationValidationError,
            match=f"auth must be an? {expected_auth}",
        ):
            create(
                name="Integration", model_names=["model"], auth=auth, **options
            )
        with pytest.raises(
            IntegrationValidationError,
            match=f"auth must be an? {expected_auth}",
        ):
            update(integration="integration-name", auth=auth)

        mock_api.create_integration.assert_not_called()
        mock_api.list_integrations.assert_not_called()
        mock_api.update_integration.assert_not_called()

    def test_update_rejects_unknown_provider_config_field(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Provider config validation catches unsupported fields."""
        options = {"api_key": "key", "account_id": "a" * 32}
        with pytest.raises(
            IntegrationValidationError,
            match="Unknown LLM config field account_id",
        ):
            integrations_client._patch_llm(
                provider=LlmIntegrationProvider.OPEN_AI,
                integration="integration-name",
                space=None,
                name=_UNSET,
                scopings=_UNSET,
                config=options,
            )

        mock_api.list_integrations.assert_not_called()
        mock_api.update_integration.assert_not_called()

    @pytest.mark.parametrize("operation", ["create", "update"])
    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            (
                "model_names",
                [{"api_key": "sensitive-value"}],
                r"^model_names\.0: Input should be a valid string$",
            ),
            (
                "scopings",
                [42],
                r"^scopings\.0: Input should be a valid dictionary",
            ),
        ],
    )
    def test_wraps_provider_config_validation_error(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        operation: str,
        field: str,
        value: object,
        message: str,
    ) -> None:
        """Pydantic failures retain the field path, reason, and cause."""
        method = getattr(
            integrations_client, f"{operation}_custom_llm_integration"
        )
        options = (
            {"name": "Custom", "base_url": "https://example.com"}
            if operation == "create"
            else {"integration": "integration-name"}
        )
        with pytest.raises(IntegrationValidationError, match=message) as caught:
            method(**options, is_default_models_enabled=True, **{field: value})

        assert isinstance(caught.value.__cause__, ValidationError)
        mock_api.create_integration.assert_not_called()
        mock_api.list_integrations.assert_not_called()
        mock_api.update_integration.assert_not_called()

    @pytest.mark.parametrize("operation", ["create", "update"])
    def test_llm_validation_traceback_omits_credentials(
        self,
        integrations_client: IntegrationsClient,
        operation: str,
    ) -> None:
        """Chained validation details omit the invalid credential input."""
        method = getattr(
            integrations_client, f"{operation}_custom_llm_integration"
        )
        options = (
            {"name": "Custom", "base_url": "https://example.com"}
            if operation == "create"
            else {"integration": "integration-name"}
        )
        credential = "Bearer regression-secret"
        with pytest.raises(IntegrationValidationError) as caught:
            method(
                **options,
                is_default_models_enabled=True,
                headers={"Authorization": [credential]},
            )

        error = caught.value
        cause = error.__cause__
        assert isinstance(cause, ValidationError)
        assert "headers.Authorization" in str(cause)
        assert "Input should be a valid string" in str(cause)
        assert credential not in "".join(format_exception(error))
        assert credential not in str(cause.errors())
        assert error.__context__ is None

    def test_custom_update_accepts_default_auth_without_key(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Custom can replace its auth with an API-key-free default."""
        integrations_client.update_custom_llm_integration(
            integration=_INTEGRATION_ID,
            auth=gen.CreateCustomDefaultAuth(auth_type="DEFAULT"),
        )
        body = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert body.to_dict() == {
            "type": "LLM",
            "config": {"provider": "CUSTOM", "auth": {"auth_type": "DEFAULT"}},
        }

    def test_custom_accepts_null_key_with_oauth(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """An explicit null key can accompany replacement credentials."""
        auth_options = {
            "auth_type": "OAUTH2_CLIENT_CREDENTIALS",
            "token_url": "https://example.com/token",
            "client_id": "client-id",
            "client_secret": "client-secret",
        }
        auth = gen.CreateCustomOauth2ClientCredentialsAuth(**auth_options)
        integrations_client.create_custom_llm_integration(
            name="Custom",
            base_url="https://example.com",
            model_names=["model"],
            api_key=None,
            auth=auth,
        )
        integrations_client.update_custom_llm_integration(
            integration=_INTEGRATION_ID, api_key=None, auth=auth
        )

        create_body = mock_api.create_integration.call_args.kwargs[
            "create_integration_request"
        ]
        assert create_body.to_dict()["config"] == {
            "provider": "CUSTOM",
            "base_url": "https://example.com",
            "model_names": ["model"],
            "auth": auth.to_dict(),
        }
        update_body = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert update_body.to_dict()["config"] == {
            "provider": "CUSTOM",
            "auth": auth.to_dict(),
        }

    @pytest.mark.parametrize(
        ("provider", "name", "options", "expected_config"),
        [
            ("anthropic", "ANTHROPIC", {"base_url": None}, {"base_url": None}),
            (
                "custom",
                "CUSTOM",
                {"api_key": None, "headers": None},
                {"api_key": None, "headers": None},
            ),
            ("litellm", "LITELLM", {"headers": None}, {"headers": None}),
            (
                "azure_openai",
                "AZURE_OPEN_AI",
                {"api_key": None, "headers": None},
                {"api_key": None, "headers": None},
            ),
            (
                "nvidia_nim",
                "NVIDIA_NIM",
                {
                    "api_key": None,
                    "base_url": None,
                    "headers": None,
                    "function_calling_enabled": False,
                },
                {
                    "api_key": None,
                    "base_url": None,
                    "headers": None,
                    "is_function_calling_enabled": False,
                },
            ),
        ],
    )
    def test_partial_update_preserves_explicit_clears(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        provider: str,
        name: str,
        options: dict[str, Any],
        expected_config: dict[str, Any],
    ) -> None:
        """The PATCH includes nulls, false and empty scopings supplied by callers."""
        update = getattr(
            integrations_client, f"update_{provider}_llm_integration"
        )
        update(integration=_INTEGRATION_ID, scopings=[], **options)

        body = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert body.to_dict() == {
            "type": "LLM",
            "scopings": [],
            "config": {"provider": name, **expected_config},
        }

    def test_partial_update_replaces_custom_auth(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Custom auth retains its provider-specific wire shape."""
        integrations_client.update_custom_llm_integration(
            integration=_INTEGRATION_ID,
            auth=gen.CreateCustomAuth(
                gen.CreateCustomDefaultAuth(auth_type="DEFAULT", api_key="key")
            ),
        )

        body = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert body.to_dict() == {
            "type": "LLM",
            "config": {
                "provider": "CUSTOM",
                "auth": {"auth_type": "DEFAULT", "api_key": "key"},
            },
        }

    def test_custom_create_sends_client_certificate(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """A custom create forwards the client certificate."""
        integrations_client.create_custom_llm_integration(
            name="Custom",
            base_url="https://example.com/v1",
            api_key="custom-key",
            model_names=["custom-model"],
            client_certificate=gen.CreateClientCertificateInput(
                certificate_pem="cert-pem",
                private_key_pem="key-pem",
                apply_to_token_endpoint=False,
                apply_to_model_endpoint=True,
            ),
        )

        body = mock_api.create_integration.call_args.kwargs[
            "create_integration_request"
        ]
        assert body.to_dict()["config"]["client_certificate"] == {
            "certificate_pem": "cert-pem",
            "private_key_pem": "key-pem",
            "apply_to_token_endpoint": False,
            "apply_to_model_endpoint": True,
        }

    def test_custom_update_sends_client_certificate_scopes(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """A scope-only certificate update sends no PEM fields."""
        integrations_client.update_custom_llm_integration(
            integration=_INTEGRATION_ID,
            client_certificate=gen.UpdateClientCertificateInput(
                apply_to_token_endpoint=True,
                apply_to_model_endpoint=False,
            ),
        )

        body = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert body.to_dict() == {
            "type": "LLM",
            "config": {
                "provider": "CUSTOM",
                "client_certificate": {
                    "apply_to_token_endpoint": True,
                    "apply_to_model_endpoint": False,
                },
            },
        }

    def test_custom_update_none_deletes_client_certificate(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """None sends an explicit null, which deletes the certificate."""
        integrations_client.update_custom_llm_integration(
            integration=_INTEGRATION_ID, client_certificate=None
        )

        body = mock_api.update_integration.call_args.kwargs[
            "update_integration_request"
        ]
        assert body.to_dict() == {
            "type": "LLM",
            "config": {"provider": "CUSTOM", "client_certificate": None},
        }

    def test_update_requires_changed_field(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """A provider discriminator alone is not a change."""
        with pytest.raises(
            IntegrationValidationError, match="At least one field"
        ):
            integrations_client.update_openai_llm_integration(
                integration="integration-name"
            )

        mock_api.list_integrations.assert_not_called()
        mock_api.update_integration.assert_not_called()

    @pytest.mark.parametrize(
        ("provider", "field", "invalid_value"),
        [
            ("openai", "name", None),
            ("openai", "scopings", None),
            ("openai", "function_calling_enabled", None),
            ("cloudflare", "account_id", None),
            ("custom", "base_url", None),
            ("azure_openai", "base_url", None),
            ("custom", "base_url", "\t "),
            ("litellm", "base_url", " "),
        ],
    )
    def test_update_rejects_invalid_non_nullable_fields(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        provider: str,
        field: str,
        invalid_value: object,
    ) -> None:
        """Required fields stay populated and local errors precede name lookup."""
        update = getattr(
            integrations_client, f"update_{provider}_llm_integration"
        )
        mock_api.list_integrations.side_effect = AssertionError(
            "Invalid update reached name lookup"
        )

        with pytest.raises(IntegrationValidationError, match=rf"^{field} "):
            update(integration="integration-name", **{field: invalid_value})

        mock_api.list_integrations.assert_not_called()
        mock_api.update_integration.assert_not_called()

    def test_create_requires_model_source(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """Whitespace-only model names do not satisfy the create requirement."""
        with pytest.raises(
            IntegrationValidationError, match="at least one model"
        ):
            integrations_client.create_nvidia_nim_llm_integration(
                name="no models", model_names=[" "]
            )

        mock_api.create_integration.assert_not_called()

    @pytest.mark.parametrize("operation", ["create", "update"])
    def test_custom_rejects_two_auth_sources(
        self,
        integrations_client: IntegrationsClient,
        mock_api: Mock,
        operation: str,
    ) -> None:
        """A Custom request can use either top-level key or typed auth."""
        sdk_method = getattr(
            integrations_client, f"{operation}_custom_llm_integration"
        )
        target = (
            {"name": "Custom"}
            if operation == "create"
            else {"integration": _INTEGRATION_ID}
        )
        with pytest.raises(
            IntegrationValidationError, match="either api_key or auth"
        ):
            sdk_method(
                **target,
                base_url="https://example.com",
                is_default_models_enabled=True,
                api_key="key",
                auth=gen.CreateCustomAuth(
                    gen.CreateCustomDefaultAuth(
                        auth_type="DEFAULT", api_key="second-key"
                    )
                ),
            )

        mock_api.create_integration.assert_not_called()
        mock_api.update_integration.assert_not_called()


@pytest.mark.unit
class TestIntegrationsClientUpdateAgent:
    """Tests for IntegrationsClient.update_agent()."""

    def test_update_builds_config_and_envelope(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """update_agent() should build config from provided config fields."""
        schema = {"type": "object"}
        with (
            patch(
                "arize._generated.api_client.UpdateAgentConfig"
            ) as mock_cfg_cls,
            patch(
                "arize._generated.api_client.UpdateAgentIntegrationRequest"
            ) as mock_req_cls,
            patch("arize._generated.api_client.UpdateIntegrationRequest"),
        ):
            integrations_client.update_agent(
                integration=_INTEGRATION_ID,
                name="Updated Agent",
                endpoint="https://new.example.com",
                input_schema=schema,
            )

        mock_cfg_cls.assert_called_once_with(
            endpoint="https://new.example.com",
            input_schema=schema,
        )
        mock_req_cls.assert_called_once_with(
            type="AGENT",
            name="Updated Agent",
            config=mock_cfg_cls.return_value,
        )

    def test_update_explicit_none_clears_nullable_fields(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """update_agent() should forward explicit None for description/headers."""
        with (
            patch(
                "arize._generated.api_client.UpdateAgentConfig"
            ) as mock_cfg_cls,
            patch(
                "arize._generated.api_client.UpdateAgentIntegrationRequest"
            ) as mock_req_cls,
            patch("arize._generated.api_client.UpdateIntegrationRequest"),
        ):
            integrations_client.update_agent(
                integration=_INTEGRATION_ID,
                description=None,
                headers=None,
            )

        mock_cfg_cls.assert_called_once_with(headers=None)
        mock_req_cls.assert_called_once_with(
            type="AGENT",
            description=None,
            config=mock_cfg_cls.return_value,
        )

    def test_update_no_fields_raises(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """An empty agent update raises the public validation error."""
        with pytest.raises(
            IntegrationValidationError, match="At least one field"
        ):
            integrations_client.update_agent(integration=_INTEGRATION_ID)

        mock_api.update_integration.assert_not_called()

    def test_update_agent_replaces_scopings_and_presets(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """update_agent() should include scopings and request_presets when given."""
        presets = [Mock()]
        scopings = [Mock()]
        with (
            patch(
                "arize._generated.api_client.UpdateAgentConfig"
            ) as mock_cfg_cls,
            patch(
                "arize._generated.api_client.UpdateAgentIntegrationRequest"
            ) as mock_req_cls,
            patch("arize._generated.api_client.UpdateIntegrationRequest"),
        ):
            integrations_client.update_agent(
                integration=_INTEGRATION_ID,
                request_presets=presets,
                scopings=scopings,
            )

        mock_cfg_cls.assert_called_once_with(request_presets=presets)
        mock_req_cls.assert_called_once_with(
            type="AGENT",
            scopings=scopings,
            config=mock_cfg_cls.return_value,
        )


@pytest.mark.unit
class TestIntegrationsClientDelete:
    """Tests for IntegrationsClient.delete()."""

    def test_delete_calls_api_with_integration_id(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """delete() by ID should not require a type and skip resolution."""
        integrations_client.delete(integration=_INTEGRATION_ID)

        mock_api.delete_integration.assert_called_once_with(
            integration_id=_INTEGRATION_ID
        )
        mock_api.list_integrations.assert_not_called()

    def test_delete_by_name_without_type_raises(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """delete() by name should require integration_type to resolve."""
        with pytest.raises(NotFoundError, match="integration_type"):
            integrations_client.delete(integration="my-integration")

        mock_api.list_integrations.assert_not_called()
        mock_api.delete_integration.assert_not_called()

    def test_delete_returns_none(
        self, integrations_client: IntegrationsClient, mock_api: Mock
    ) -> None:
        """delete() should return None on success."""
        result = integrations_client.delete(
            integration=_INTEGRATION_ID, integration_type=IntegrationType.LLM
        )

        assert result is None
