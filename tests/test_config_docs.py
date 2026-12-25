from __future__ import annotations

import json
from pathlib import Path

from chinchilla_brain_flash_rag_mcp.config_docs import (
    configuration_guide,
    configuration_help,
    starter_config,
    starter_config_text,
)


def test_bundled_starter_matches_repository_example() -> None:
    root_example = Path(__file__).resolve().parents[1] / "config.example.json"
    assert json.loads(root_example.read_text(encoding="utf-8")) == starter_config()
    assert starter_config_text() == root_example.read_text(encoding="utf-8")


def test_configuration_guide_documents_every_supported_key() -> None:
    data = configuration_help()
    guide = configuration_guide()

    for field in data["required"]:
        for key in field["keys"]:
            assert f"`{key}`" in guide
    for field in data["optional"]:
        assert f"`{field['name']}`" in guide
    for provider in data["providers"]:
        assert f"### {provider['provider']}" in guide
    assert data["starter_config"] == starter_config()
    assert "## Connecting a harness" in guide
    assert "command: uvx" in guide
    assert "Example bundle patch:" in guide
    assert "## Starter configuration" in guide
    assert "When you switch provider or model" in guide


def test_harness_examples_use_uvx_primary() -> None:
    harness = configuration_help()["harness"]
    server = harness["mcp_json_example"]["mcpServers"]["chinchilla-brain-flash-rag-mcp"]

    assert server["command"] == "uvx"
    assert server["args"] == [
        "chinchilla-brain-flash-rag-mcp",
        "--config",
        "/absolute/path/to/config.json",
        "serve",
    ]
    assert "uvx chinchilla-brain-flash-rag-mcp" in harness["guidance"][2]
    assert "fallback" in harness["guidance"][2]

    dsh = harness["dsh_yaml_example"]
    assert "- insert:" in dsh
    assert "command: uvx" in dsh
    assert "!!js process.env.OPENAI_API_KEY" in dsh


def test_readme_dsh_example_uses_uvx() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    dsh_section = readme.split("For DeepSeek Harness", 1)[1]

    assert "command: uvx" in dsh_section
    assert "args: ['chinchilla-brain-flash-rag-mcp', '--config'" in dsh_section
