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
    assert "## Starter configuration" in guide
    assert "When you switch provider or model" in guide
