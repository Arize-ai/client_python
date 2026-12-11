"""Unit tests for src/arize/projects/client.py."""

from __future__ import annotations

import logging
from unittest.mock import Mock, create_autospec, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from urllib3.response import HTTPResponse

from arize._generated.api_client import ApiClient, Configuration, ProjectsApi
from arize._generated.api_client.rest import RESTResponse
from arize.projects.client import ProjectsClient
from arize.projects.types import ProjectType


@pytest.fixture
def mock_api() -> Mock:
    """Provide a mock ProjectsApi instance."""
    return create_autospec(ProjectsApi, instance=True)


@pytest.fixture
def projects_client(mock_sdk_config: Mock, mock_api: Mock) -> ProjectsClient:
    """Provide a ProjectsClient with mocked internals."""
    with patch(
        "arize._generated.api_client.ProjectsApi", return_value=mock_api
    ):
        return ProjectsClient(
            sdk_config=mock_sdk_config,
            generated_client=Mock(),
        )


@pytest.mark.unit
class TestProjectsClientInit:
    """Tests for ProjectsClient.__init__()."""

    def test_stores_sdk_config(
        self, mock_sdk_config: Mock, mock_api: Mock
    ) -> None:
        """Constructor should store sdk_config on the instance."""
        with patch(
            "arize._generated.api_client.ProjectsApi", return_value=mock_api
        ):
            client = ProjectsClient(
                sdk_config=mock_sdk_config,
                generated_client=Mock(),
            )
        assert client._sdk_config is mock_sdk_config

    def test_creates_projects_api_with_generated_client(
        self, mock_sdk_config: Mock
    ) -> None:
        """Constructor should pass generated_client to ProjectsApi."""
        mock_generated_client = Mock()
        with patch(
            "arize._generated.api_client.ProjectsApi"
        ) as mock_projects_api_cls:
            ProjectsClient(
                sdk_config=mock_sdk_config,
                generated_client=mock_generated_client,
            )
        mock_projects_api_cls.assert_called_once_with(mock_generated_client)


@pytest.mark.unit
class TestProjectsClientList:
    """Tests for ProjectsClient.list()."""

    def test_list_with_space_id(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """list() should resolve a base64 resource ID space value to space_id."""
        projects_client.list(
            name="my-project",
            space="U3BhY2U6OTA1MDoxSmtS",
            limit=25,
            cursor="cursor-xyz",
        )

        mock_api.list_projects.assert_called_once_with(
            space_id="U3BhY2U6OTA1MDoxSmtS",
            space_name=None,
            name="my-project",
            limit=25,
            cursor="cursor-xyz",
            project_type=None,
        )

    def test_list_with_space_name(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """list() should resolve a non-prefixed space value to space_name."""
        projects_client.list(
            name="my-project",
            space="my-space",
            limit=25,
            cursor="cursor-xyz",
        )

        mock_api.list_projects.assert_called_once_with(
            space_id=None,
            space_name="my-space",
            name="my-project",
            limit=25,
            cursor="cursor-xyz",
            project_type=None,
        )

    def test_list_defaults(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """list() should default space/name/cursor to None and limit to 50."""
        projects_client.list()

        mock_api.list_projects.assert_called_once_with(
            space_id=None,
            space_name=None,
            name=None,
            limit=50,
            cursor=None,
            project_type=None,
        )

    def test_list_returns_api_response(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """list() should propagate the return value from projects_list."""
        expected = Mock()
        mock_api.list_projects.return_value = expected

        result = projects_client.list()

        assert result is expected

    def test_list_emits_beta_prerelease_warning(
        self,
        projects_client: ProjectsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        projects_client.list()

        assert any(
            "BETA" in record.message and "projects.list" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
class TestProjectsClientCreate:
    """Tests for ProjectsClient.create()."""

    def test_create_resolves_space_and_builds_request(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """create() should resolve space, build CreateProjectRequest, and call projects_create."""
        with (
            patch(
                "arize.projects.client._find_space_id",
                return_value="resolved-space-id",
            ) as mock_resolve,
            patch(
                "arize._generated.api_client.CreateProjectRequest"
            ) as mock_request_cls,
        ):
            mock_request_cls.return_value = Mock()

            projects_client.create(name="my-project", space="my-space")

        mock_resolve.assert_called_once_with(
            projects_client._spaces_api, "my-space"
        )
        mock_request_cls.assert_called_once_with(
            name="my-project",
            space_id="resolved-space-id",
        )
        mock_api.create_project.assert_called_once_with(
            create_project_request=mock_request_cls.return_value
        )

    def test_create_returns_api_response(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """create() should propagate the return value from projects_create."""
        expected = Mock()
        mock_api.create_project.return_value = expected

        with (
            patch("arize.projects.client._find_space_id", return_value="sid"),
            patch("arize._generated.api_client.CreateProjectRequest"),
        ):
            result = projects_client.create(name="proj", space="space-id")

        assert result is expected


@pytest.mark.unit
class TestProjectsClientUpdate:
    """Tests for ProjectsClient.update()."""

    def test_update_resolves_project_and_builds_request(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """update() should resolve the project ID, build UpdateProjectRequest, and call projects_update."""
        with (
            patch(
                "arize.projects.client._find_project_id",
                return_value="resolved-project-id",
            ) as mock_resolve,
            patch(
                "arize._generated.api_client.UpdateProjectRequest"
            ) as mock_request_cls,
        ):
            mock_request_cls.return_value = Mock()

            projects_client.update(
                project="my-project",
                space="my-space",
                name="renamed-project",
            )

        mock_resolve.assert_called_once_with(
            api=projects_client._api,
            spaces_api=projects_client._spaces_api,
            project="my-project",
            space="my-space",
        )
        mock_request_cls.assert_called_once_with(name="renamed-project")
        mock_api.update_project.assert_called_once_with(
            project_id="resolved-project-id",
            update_project_request=mock_request_cls.return_value,
        )

    def test_update_with_project_id_skips_space(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """update() with a resource ID should pass space=None to _find_project_id."""
        project_id = "UHJvamVjdDoxOjEyMw=="
        with (
            patch(
                "arize.projects.client._find_project_id",
                return_value=project_id,
            ) as mock_resolve,
            patch("arize._generated.api_client.UpdateProjectRequest"),
        ):
            projects_client.update(project=project_id, name="renamed-project")

        mock_resolve.assert_called_once_with(
            api=projects_client._api,
            spaces_api=projects_client._spaces_api,
            project=project_id,
            space=None,
        )

    def test_update_returns_api_response(
        self, projects_client: ProjectsClient, mock_api: Mock
    ) -> None:
        """update() should propagate the return value from projects_update."""
        expected = Mock()
        mock_api.update_project.return_value = expected

        with (
            patch("arize.projects.client._find_project_id", return_value="pid"),
            patch("arize._generated.api_client.UpdateProjectRequest"),
        ):
            result = projects_client.update(
                project="proj", space="space-id", name="new-name"
            )

        assert result is expected

    def test_update_emits_beta_prerelease_warning(
        self,
        projects_client: ProjectsClient,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """First call should emit the BETA prerelease warning."""
        from arize import pre_releases

        pre_releases._WARNED.clear()
        caplog.set_level(logging.WARNING)

        with (
            patch("arize.projects.client._find_project_id", return_value="pid"),
            patch("arize._generated.api_client.UpdateProjectRequest"),
        ):
            projects_client.update(
                project="proj", space="space-id", name="new-name"
            )

        assert any(
            "BETA" in record.message and "projects.update" in record.message
            for record in caplog.records
        )


@pytest.mark.unit
def test_list_forwards_project_type(
    projects_client: ProjectsClient, mock_api: Mock
) -> None:
    """Forward the public enum with the page cursor."""
    projects_client.list(project_type=ProjectType.HARNESS, cursor="next")
    assert (
        mock_api.list_projects.call_args.kwargs["project_type"]
        == ProjectType.HARNESS
    )
    assert mock_api.list_projects.call_args.kwargs["cursor"] == "next"


@pytest.mark.unit
@pytest.mark.parametrize(
    "project_type",
    [
        ProjectType.APPLICATION,
        ProjectType.HARNESS,
        ProjectType.EXPERIMENT,
        None,
    ],
)
def test_list_serializes_project_type_in_request_url(
    project_type: ProjectType | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated_client = ApiClient(Configuration(host="https://api.example.com"))
    projects_client = ProjectsClient(
        sdk_config=Mock(), generated_client=generated_client
    )
    request_urls: list[str] = []

    def request(method: str, url: str, **_kwargs: object) -> RESTResponse:
        request_urls.append(url)
        return RESTResponse(
            HTTPResponse(
                body=b'{"projects":[],"pagination":{"has_more":false}}',
                status=200,
                headers={"content-type": "application/json"},
            )
        )

    monkeypatch.setattr(generated_client.rest_client, "request", request)
    projects_client.list(project_type=project_type)

    query = parse_qs(urlsplit(request_urls[0]).query, keep_blank_values=True)
    if project_type is None:
        assert "project_type" not in query
    else:
        assert query["project_type"] == [project_type.value]
