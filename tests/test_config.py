from __future__ import annotations

import json

import pytest
from conftest import make_config, write_config

from chinchilla_brain_flash_rag_mcp.config import (
    ConfigError,
    infer_provider,
    load_config,
    sanitize_url,
)


def test_openai_default_route_and_bearer_auth(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="openai",
        endpoint="https://api.openai.com/v1",
        api_key="sk-test",
        dimensions=None,
    )
    assert cfg.endpoint == "https://api.openai.com/v1/embeddings"
    assert cfg.auth_header_name == "Authorization"
    assert cfg.auth_header_value == "Bearer sk-test"
    assert cfg.send_model is True
    assert cfg.dimensions is None


def test_azure_openai_and_foundry_routes(tmp_path, embedding_server):
    azure = make_config(
        tmp_path / "azure",
        embedding_server,
        provider="azure_openai",
        endpoint="https://resource.openai.azure.com",
        model="embedding-deployment",
        api_key="azure-key",
        dimensions=None,
    )
    assert azure.endpoint == (
        "https://resource.openai.azure.com/openai/deployments/"
        "embedding-deployment/embeddings?api-version=2024-10-21"
    )
    assert azure.auth_header_name == "api-key"
    assert azure.auth_header_value == "azure-key"
    assert azure.send_model is False

    foundry = make_config(
        tmp_path / "foundry",
        embedding_server,
        provider="azure_foundry",
        endpoint="https://resource.services.ai.azure.com",
        model="text-embedding-3-small",
        api_key="foundry-key",
        dimensions=None,
    )
    assert foundry.endpoint == (
        "https://resource.services.ai.azure.com/models/embeddings?api-version=2024-05-01-preview"
    )
    assert foundry.auth_header_name == "api-key"
    assert foundry.auth_header_value == "foundry-key"
    assert foundry.send_model is True


def test_complete_embeddings_route_is_not_duplicated(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="openai_compatible",
        endpoint="https://embed.example.test/custom/embeddings?tenant=abc",
        dimensions=None,
    )
    assert cfg.endpoint == ("https://embed.example.test/custom/embeddings?tenant=abc")


def test_provider_inference():
    assert infer_provider("https://api.openai.com/v1") == "openai"
    assert infer_provider("https://resource.openai.azure.com") == "azure_openai"
    assert (
        infer_provider("https://resource.services.ai.azure.com/models/embeddings")
        == "azure_foundry"
    )
    assert infer_provider("https://resource.services.ai.azure.com/providers/cohere/v2") == "cohere"
    assert infer_provider("https://embed.example.test/v1") == "openai_compatible"


def test_api_key_env_and_redaction(tmp_path, embedding_server, monkeypatch):
    monkeypatch.setenv("TEST_EMBEDDING_KEY", "super-secret-value")
    path = write_config(
        tmp_path,
        embedding_server,
        api_key=None,
        api_key_env="TEST_EMBEDDING_KEY",
    )
    cfg = load_config(path)
    assert cfg.api_key == "super-secret-value"
    public = cfg.to_public_dict()
    assert public["api_key"] == "***"
    assert public["api_key_env"] == "TEST_EMBEDDING_KEY"
    assert "super-secret-value" not in json.dumps(public)


def test_rejects_unknown_and_invalid_settings(tmp_path, embedding_server):
    documents = tmp_path / "documents"
    documents.mkdir()

    with pytest.raises(ConfigError, match="Unknown configuration key"):
        make_config(tmp_path, embedding_server, typo="value")

    with pytest.raises(ConfigError, match="is not set or empty"):
        load_config(
            write_config(
                tmp_path,
                embedding_server,
                api_key=None,
                api_key_env="MISSING_EMBEDDING_KEY",
            )
        )

    with pytest.raises(ConfigError, match="loopback"):
        make_config(
            tmp_path,
            embedding_server,
            endpoint="http://embed.example.test/v1",
        )

    with pytest.raises(ConfigError, match="must not contain credentials"):
        make_config(
            tmp_path,
            embedding_server,
            endpoint="https://user:password@embed.example.test/v1",
        )

    with pytest.raises(ConfigError, match="finite"):
        make_config(
            tmp_path,
            embedding_server,
            auto_refresh_max_age_days=float("nan"),
        )

    with pytest.raises(ConfigError, match="auto_refresh_background"):
        make_config(
            tmp_path,
            embedding_server,
            auto_refresh_background="yes",
        )

    default_cfg = make_config(tmp_path / "background-default", embedding_server)
    assert default_cfg.auto_refresh_background is True
    sync_cfg = make_config(
        tmp_path / "background-off",
        embedding_server,
        auto_refresh_background=False,
    )
    assert sync_cfg.auto_refresh_background is False


def test_relative_directories_and_path_validation(tmp_path, embedding_server):
    (tmp_path / "docs-a").mkdir()
    (tmp_path / "docs-b").mkdir()
    cfg = make_config(
        tmp_path,
        embedding_server,
        directories=[
            "./docs-a",
            {"name": "team", "path": "./docs-b"},
        ],
        data_dir="./state",
    )
    assert [(item.name, item.path) for item in cfg.directories] == [
        ("docs-a", (tmp_path / "docs-a").resolve()),
        ("team", (tmp_path / "docs-b").resolve()),
    ]
    assert cfg.data_dir == (tmp_path / "state").resolve()

    (tmp_path / "docs-a" / "child").mkdir()
    with pytest.raises(ConfigError, match="must not be nested"):
        make_config(
            tmp_path,
            embedding_server,
            directories=["./docs-a", "./docs-a/child"],
            data_dir="./state",
        )

    with pytest.raises(ConfigError, match="must not be inside source directory"):
        make_config(
            tmp_path,
            embedding_server,
            directories=["./docs-a"],
            data_dir="./docs-a/state",
        )

    with pytest.raises(ConfigError, match="does not exist"):
        make_config(
            tmp_path,
            embedding_server,
            directories=["./missing"],
            data_dir="./state",
        )


def test_secret_query_values_are_sanitized(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="openai_compatible",
        endpoint="https://embed.example.test/embeddings?api-key=secret&tenant=abc",
        dimensions=None,
    )
    public = cfg.to_public_dict()
    assert public["endpoint"] == ("https://embed.example.test/embeddings?api-key=***&tenant=abc")
    assert "api-key=secret" not in json.dumps(public)
    assert (
        sanitize_url("https://embed.example.test/embeddings?api_key=secret&tenant=abc")
        == "https://embed.example.test/embeddings?api_key=***&tenant=abc"
    )
    assert sanitize_url("https://user:password@example.test/path?token=abc") == (
        "https://example.test/path?token=***"
    )


def test_image_config_defaults_and_foundry_route(tmp_path, embedding_server):
    default = make_config(tmp_path / "default", embedding_server)
    assert default.index_images is False
    assert default.image_endpoint is None
    assert default.image_max_file_bytes == 20 * 1024 * 1024
    assert default.image_max_dimension == 1024
    assert default.image_jpeg_quality == 85

    foundry = make_config(
        tmp_path / "foundry",
        embedding_server,
        provider="azure_foundry",
        endpoint="https://resource.services.ai.azure.com",
        model="embed-v5.0-pro",
        api_key="foundry-key",
        dimensions=None,
        index_images=True,
    )
    assert foundry.endpoint == (
        "https://resource.services.ai.azure.com/models/embeddings?api-version=2024-05-01-preview"
    )
    assert foundry.image_endpoint == (
        "https://resource.services.ai.azure.com/models/images/embeddings"
        "?api-version=2024-05-01-preview"
    )
    public = foundry.to_public_dict()
    assert public["index_images"] is True
    assert public["image_endpoint"] == foundry.image_endpoint


def test_image_endpoint_override_and_validation(tmp_path, embedding_server):
    custom = make_config(
        tmp_path / "custom",
        embedding_server,
        provider="openai_compatible",
        endpoint="https://embed.example.test/v1",
        index_images=True,
        image_endpoint="https://embed.example.test/images/embeddings?token=secret",
    )
    assert custom.image_endpoint == "https://embed.example.test/images/embeddings?token=secret"
    public = custom.to_public_dict()
    assert public["image_endpoint"] == "https://embed.example.test/images/embeddings?token=***"
    assert "token=secret" not in json.dumps(public)

    with pytest.raises(ConfigError, match="image_endpoint"):
        make_config(
            tmp_path / "missing-endpoint",
            embedding_server,
            provider="openai_compatible",
            index_images=True,
        )

    with pytest.raises(ConfigError, match="models/embeddings"):
        make_config(
            tmp_path / "foundry-v1",
            embedding_server,
            provider="azure_foundry",
            endpoint="https://resource.services.ai.azure.com/openai/v1",
            index_images=True,
        )

    with pytest.raises(ConfigError, match="image_max_dimension"):
        make_config(
            tmp_path / "small-image",
            embedding_server,
            index_images=True,
            image_endpoint="https://embed.example.test/images/embeddings",
            image_max_dimension=64,
        )

    with pytest.raises(ConfigError, match="image_jpeg_quality"):
        make_config(
            tmp_path / "bad-quality",
            embedding_server,
            index_images=True,
            image_endpoint="https://embed.example.test/images/embeddings",
            image_jpeg_quality=96,
        )

    with pytest.raises(ConfigError, match="image_max_file_bytes"):
        make_config(
            tmp_path / "bad-image-size",
            embedding_server,
            index_images=True,
            image_endpoint="https://embed.example.test/images/embeddings",
            image_max_file_bytes=0,
        )


def test_cohere_v2_foundry_routes_and_image_endpoint(tmp_path, embedding_server):
    foundry = make_config(
        tmp_path / "foundry",
        embedding_server,
        provider="cohere",
        endpoint="https://resource.services.ai.azure.com",
        model="Cohere-Embed-V5-Fast",
        api_key="cohere-key",
        dimensions=None,
        index_images=True,
    )
    assert foundry.endpoint == ("https://resource.services.ai.azure.com/providers/cohere/v2/embed")
    assert foundry.image_endpoint == foundry.endpoint
    assert foundry.auth_header_name == "Authorization"
    assert foundry.auth_header_value == "Bearer cohere-key"

    v2_base = make_config(
        tmp_path / "v2-base",
        embedding_server,
        provider="cohere_foundry",
        endpoint="https://resource.services.ai.azure.com/providers/cohere/v2",
        model="Cohere-Embed-V5-Fast",
        api_key="cohere-key",
        dimensions=None,
    )
    assert v2_base.endpoint == ("https://resource.services.ai.azure.com/providers/cohere/v2/embed")

    complete = make_config(
        tmp_path / "complete",
        embedding_server,
        provider="cohere",
        endpoint="https://resource.services.ai.azure.com/providers/cohere/v2/embed",
        model="Cohere-Embed-V5-Fast",
        api_key="cohere-key",
        dimensions=None,
    )
    assert complete.endpoint == ("https://resource.services.ai.azure.com/providers/cohere/v2/embed")

    hosted = make_config(
        tmp_path / "hosted",
        embedding_server,
        provider="cohere",
        endpoint="https://api.cohere.com/v2",
        model="embed-v5.0-fast",
        api_key="cohere-key",
        dimensions=None,
    )
    assert hosted.endpoint == "https://api.cohere.com/v2/embed"
