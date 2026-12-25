from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from chinchilla_brain_flash_rag_mcp.config import Config, load_config

DEFAULT_DIMENSION = 16


def deterministic_embedding(text: str, dimension: int = DEFAULT_DIMENSION) -> list[float]:
    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    vector = [0.0] * dimension
    for word in words:
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % dimension
        vector[bucket] += 1.0
        vector[(bucket + 1) % dimension] += 0.25
    if not any(vector):
        vector[0] = 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def _image_embedding(data_url: str, dimension: int = DEFAULT_DIMENSION) -> list[float]:
    """Map an image's dominant channel to a color word for deterministic search tests."""
    if "," not in data_url:
        return deterministic_embedding(data_url, dimension)
    _, encoded = data_url.split(",", 1)
    try:
        raw = base64.b64decode(encoded)
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            red, green, blue = rgb.resize((1, 1)).getpixel((0, 0))
    except Exception:  # noqa: BLE001 - malformed test image falls back to text hashing
        return deterministic_embedding(data_url, dimension)
    if max(red, green, blue) - min(red, green, blue) < 20:
        color = "gray"
    elif red >= green and red >= blue:
        color = "red"
    elif green >= red and green >= blue:
        color = "green"
    else:
        color = "blue"
    return deterministic_embedding(color, dimension)


@dataclass
class _MockState:
    dimension: int
    requests: list[dict[str, Any]] = field(default_factory=list)
    fail_next: int = 0
    fail_status: int = 500


class _MockHandler(BaseHTTPRequestHandler):
    server_version = "FlashRagMock/1.0"

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        state: _MockState = self.server.state  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid json"})
            return
        state.requests.append(
            {
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": body,
            }
        )
        if state.fail_next > 0:
            state.fail_next -= 1
            self._send_json(state.fail_status, {"error": "temporary failure"})
            return

        if "texts" in body or "inputs" in body:
            cohere_inputs = body.get("texts", body.get("inputs"))
            if isinstance(cohere_inputs, str):
                cohere_inputs = [cohere_inputs]
            if not isinstance(cohere_inputs, list):
                self._send_json(400, {"error": "texts or inputs must be a list"})
                return
            vectors: list[list[float]] = []
            for item in cohere_inputs:
                content = item.get("content") if isinstance(item, dict) else None
                if isinstance(content, list):
                    vector: list[float] | None = None
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "image"
                            and isinstance(part.get("image"), str)
                        ):
                            vector = _image_embedding(part["image"], state.dimension)
                            break
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "text"
                            and isinstance(part.get("text"), str)
                        ):
                            vector = deterministic_embedding(part["text"], state.dimension)
                    vectors.append(
                        vector
                        if vector is not None
                        else deterministic_embedding(str(item), state.dimension)
                    )
                else:
                    vectors.append(deterministic_embedding(str(item), state.dimension))
            self._send_json(
                200,
                {
                    "id": "mock-cohere",
                    "response_type": "embeddings_by_type",
                    "embeddings": {"float": vectors},
                },
            )
            return

        inputs = body.get("input")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list):
            self._send_json(400, {"error": "input must be a string or list"})
            return
        vectors: list[list[float]] = []
        for item in inputs:
            if isinstance(item, dict) and isinstance(item.get("image"), str):
                vectors.append(_image_embedding(item["image"], state.dimension))
            elif isinstance(item, dict):
                vectors.append(deterministic_embedding(str(item), state.dimension))
            else:
                vectors.append(deterministic_embedding(str(item), state.dimension))
        self._send_json(
            200,
            {
                "data": [
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": vector,
                    }
                    for index, vector in enumerate(vectors)
                ]
            },
        )

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class MockEmbeddingServer:
    def __init__(self, dimension: int = DEFAULT_DIMENSION) -> None:
        self.state = _MockState(dimension=dimension)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        self._httpd.state = self.state  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="mock-embedding-server",
            daemon=True,
        )

    @property
    def dimension(self) -> int:
        return self.state.dimension

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def root_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.state.requests

    def start(self) -> MockEmbeddingServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def embedding_server() -> MockEmbeddingServer:
    server = MockEmbeddingServer().start()
    try:
        yield server
    finally:
        server.stop()


def write_config(
    project_dir: Path,
    server: MockEmbeddingServer,
    *,
    api_key: str | None = "test-secret",
    **overrides: Any,
) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    if "directories" not in overrides and "directory" not in overrides:
        (project_dir / "documents").mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "directories": ["./documents"],
        "data_dir": "./data",
        "provider": "openai_compatible",
        "endpoint": server.base_url,
        "model": "test-embedding",
        "dimensions": server.dimension,
    }
    if api_key is not None:
        config["api_key"] = api_key
    config.update(overrides)
    path = project_dir / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def make_config(project_dir: Path, server: MockEmbeddingServer, **overrides: Any) -> Config:
    return load_config(write_config(project_dir, server, **overrides))
