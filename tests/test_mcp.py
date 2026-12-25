from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from conftest import write_config

from chinchilla_brain_flash_rag_mcp import __version__


class StdioClient:
    def __init__(self, config_path: Path) -> None:
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "chinchilla_brain_flash_rag_mcp",
                "serve",
                "--config",
                str(config_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.messages: queue.Queue[str] = queue.Queue()
        self.stderr: list[str] = []
        self._next_id = 0
        assert self.process.stdout is not None
        assert self.process.stderr is not None
        self._stdout_reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_reader.start()
        self._stderr_reader.start()

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.messages.put(line)

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.stderr.append(line)

    def send(self, payload: dict) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.send(payload)

    def request(self, method: str, params: dict, timeout: float = 20) -> dict:
        self._next_id += 1
        request_id = self._next_id
        self.send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }
        )
        while True:
            line = self.messages.get(timeout=timeout)
            message = json.loads(line)
            if message.get("id") == request_id:
                return message

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)


def _modern_meta() -> dict:
    return {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "pytest", "version": "1.0"},
    }


def _call(client: StdioClient, name: str, arguments: dict, meta: dict | None) -> dict:
    params: dict = {"name": name, "arguments": arguments}
    if meta is not None:
        params["_meta"] = meta
    return client.request("tools/call", params)


@pytest.mark.parametrize("mode", ["legacy", "modern"])
def test_mcp_stdio_tools_and_errors(tmp_path, embedding_server, mode):
    project = tmp_path / mode
    documents = project / "documents"
    documents.mkdir(parents=True)
    (documents / "guide.md").write_text(
        "# Guide\n\n## Alpha\n\nMCP alpha content.\n", encoding="utf-8"
    )
    config_path = write_config(project, embedding_server)
    client = StdioClient(config_path)
    meta = _modern_meta() if mode == "modern" else None
    try:
        if mode == "legacy":
            initialize = client.request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            )
            result = initialize["result"]
            assert result["protocolVersion"] == "2025-06-18"
            assert result["serverInfo"] == {
                "name": "chinchilla-brain-flash-rag-mcp",
                "version": __version__,
            }
            assert "config_help" in result.get("instructions", "")
            client.notify("notifications/initialized", {})
            list_params: dict = {}
        else:
            discover = client.request("server/discover", {"_meta": meta})
            assert discover["result"]["supportedVersions"] == ["2026-07-28"]
            server_info = discover["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]
            assert server_info == {
                "name": "chinchilla-brain-flash-rag-mcp",
                "version": __version__,
            }
            list_params = {"_meta": meta}

        tools = client.request("tools/list", list_params)
        tool_list = tools["result"]["tools"]
        assert {tool["name"] for tool in tool_list} == {
            "search",
            "index",
            "refresh",
            "status",
            "report",
            "check_freshness",
            "config_help",
        }
        assert all("inputSchema" in tool for tool in tool_list)

        config_help = _call(client, "config_help", {}, meta)
        assert config_help["result"]["isError"] is False
        guide = config_help["result"]["content"][0]["text"]
        assert "## Required values" in guide
        assert "`api_key_env`" in guide
        assert "## Provider and endpoint" in guide
        assert "DeepSeek Harness" in guide
        assert "uvx chinchilla-brain-flash-rag-mcp" in guide
        assert "command: uvx" in guide

        status = _call(client, "status", {}, meta)
        assert status["result"]["isError"] is False
        assert status["result"]["structuredContent"]["initialized"] is False

        failed_search = _call(client, "search", {"query": "alpha"}, meta)
        assert failed_search["result"]["isError"] is True
        error_text = failed_search["result"]["content"][0]["text"]
        assert "not been built" in error_text

        indexed = _call(client, "index", {}, meta)
        assert indexed["result"]["isError"] is False
        assert indexed["result"]["structuredContent"]["stats"]["files_added"] == 1

        search = _call(client, "search", {"query": "alpha", "top_k": 2}, meta)
        assert search["result"]["isError"] is False
        search_payload = search["result"]["structuredContent"]
        assert search_payload["count"] >= 1
        assert search_payload["results"][0]["file"] == "documents/guide.md"

        report = _call(client, "report", {}, meta)
        assert report["result"]["structuredContent"]["files_indexed"] == 1

        freshness = _call(client, "check_freshness", {"max_age_days": 3}, meta)
        assert freshness["result"]["isError"] is False
    finally:
        client.close()
    assert not any("Traceback" in line for line in client.stderr)
