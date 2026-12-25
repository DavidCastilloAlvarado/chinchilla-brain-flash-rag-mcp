from __future__ import annotations

import json

from conftest import write_config

from chinchilla_brain_flash_rag_mcp.cli import main


def test_cli_commands_and_json_output(tmp_path, embedding_server, capsys):
    project = tmp_path / "cli"
    documents = project / "documents"
    documents.mkdir(parents=True)
    (documents / "guide.md").write_text(
        "# Guide\n\n## Alpha\n\nCLI alpha content.\n", encoding="utf-8"
    )
    config_path = write_config(project, embedding_server)

    assert main(["--config", str(config_path), "index", "--json"]) == 0
    index_payload = json.loads(capsys.readouterr().out)
    assert index_payload["stats"]["files_added"] == 1
    assert index_payload["model"] == "test-embedding"

    assert (
        main(
            [
                "--config",
                str(config_path),
                "search",
                "alpha",
                "--top-k",
                "2",
                "--json",
            ]
        )
        == 0
    )
    search_payload = json.loads(capsys.readouterr().out)
    assert search_payload["mode"] == "hybrid"
    assert search_payload["count"] >= 1
    assert search_payload["results"][0]["file"] == "documents/guide.md"

    # Aliases and the config option after the subcommand are supported.
    assert main(["status", "--config", str(config_path), "--json"]) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["initialized"] is True

    assert main(["--config", str(config_path), "report", "--json"]) == 0
    report_payload = json.loads(capsys.readouterr().out)
    assert report_payload["files_indexed"] == 1

    assert main(["--config", str(config_path), "config"]) == 0
    public_payload = json.loads(capsys.readouterr().out)
    assert public_payload["api_key"] == "***"
    assert "test-secret" not in json.dumps(public_payload)

    assert main(["--config", str(config_path), "check-freshness", "--json"]) == 0
    freshness_payload = json.loads(capsys.readouterr().out)
    assert freshness_payload["db_fresh"] is True

    # A second build without --rebuild is a specific error.
    assert main(["--config", str(config_path), "index"]) == 2
    captured = capsys.readouterr()
    assert "already exists" in captured.err

    assert main(["--config", str(config_path), "search", "   "]) == 1
    captured = capsys.readouterr()
    assert "must not be empty" in captured.err


def test_cli_uninitialized_and_missing_config(tmp_path, embedding_server, capsys):
    project = tmp_path / "uninitialized"
    (project / "documents").mkdir(parents=True)
    config_path = write_config(project, embedding_server)

    assert main(["--config", str(config_path), "status", "--json"]) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["initialized"] is False

    assert main(["--config", str(config_path), "report"]) == 2
    assert "not been built" in capsys.readouterr().err
    assert main(["--config", str(config_path), "search", "alpha"]) == 2
    assert "not been built" in capsys.readouterr().err

    missing = tmp_path / "missing.json"
    assert main(["--config", str(missing), "status"]) == 1
    assert "not found" in capsys.readouterr().err
