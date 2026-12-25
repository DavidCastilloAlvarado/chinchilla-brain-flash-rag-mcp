"""HTTPS embedding client for OpenAI, Azure and Cohere v2 APIs."""

from __future__ import annotations

import base64
import binascii
import json
import math
import time
from typing import Any

import httpx
import numpy as np

from . import __version__
from .config import Config
from .errors import EmbeddingError

_RETRYABLE_STATUSES = {408, 425, 429, 500, 502, 503, 504}
_ERROR_BODY_LIMIT = 2000
IMAGE_REQUEST_MAX_BYTES = 18 * 1024 * 1024
_IMAGE_MAX_BATCH_SIZE = 96
_TEXT_MAX_BATCH_SIZE = 96


def parse_embedding_response(
    body: str,
    expected_count: int,
    requested_dimensions: int | None,
) -> list[list[float]]:
    """Parse ``{ "data": [{ "index": 0, "embedding": [...] }] }``."""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise EmbeddingError("Response is not valid JSON in the embeddings schema") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise EmbeddingError("Response is not valid JSON in the embeddings schema")
    data = payload["data"]
    if len(data) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embeddings but provider returned {len(data)}"
        )

    all_indexed = all(
        isinstance(item, dict) and isinstance(item.get("index"), int) for item in data
    )
    parsed: list[tuple[int, list[float]]] = []
    for position, item in enumerate(data):
        if not isinstance(item, dict):
            raise EmbeddingError("Embedding response item is not an object")
        index = item.get("index") if all_indexed else position
        if isinstance(index, bool) or not isinstance(index, int):
            raise EmbeddingError("Embedding response has a non-integer index")
        embedding = item.get("embedding")
        if isinstance(embedding, list):
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in embedding
            ):
                raise EmbeddingError("Embedding response contains a non-numeric value")
            vector = [float(value) for value in embedding]
        elif isinstance(embedding, str):
            vector = _decode_base64_embedding(embedding)
        else:
            raise EmbeddingError("Embedding response item has no usable 'embedding'")
        if not vector:
            raise EmbeddingError("Provider returned an empty embedding vector")
        parsed.append((index, vector))

    if all_indexed:
        parsed.sort(key=lambda pair: pair[0])
        for position, (index, _) in enumerate(parsed):
            if index != position:
                raise EmbeddingError(
                    "Provider returned non-contiguous embedding indexes "
                    f"(expected {position}, found {index})"
                )

    return _finalize_vectors([vector for _, vector in parsed], requested_dimensions)


def parse_cohere_embedding_response(
    body: str,
    expected_count: int,
    requested_dimensions: int | None,
) -> list[list[float]]:
    """Parse Cohere v2 ``{"embeddings": {"float": [[...]]}}`` responses."""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise EmbeddingError("Response is not valid JSON in the Cohere embeddings schema") from exc
    if not isinstance(payload, dict):
        raise EmbeddingError("Response is not valid JSON in the Cohere embeddings schema")
    embeddings = payload.get("embeddings")
    if isinstance(embeddings, dict):
        raw_vectors = embeddings.get("float")
    elif isinstance(embeddings, list):
        raw_vectors = embeddings
    else:
        raw_vectors = None
    if not isinstance(raw_vectors, list):
        raise EmbeddingError("Response is not valid JSON in the Cohere embeddings schema")
    if len(raw_vectors) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embeddings but provider returned {len(raw_vectors)}"
        )

    vectors: list[list[float]] = []
    for embedding in raw_vectors:
        if isinstance(embedding, list):
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in embedding
            ):
                raise EmbeddingError("Embedding response contains a non-numeric value")
            vector = [float(value) for value in embedding]
        elif isinstance(embedding, str):
            vector = _decode_base64_embedding(embedding)
        else:
            raise EmbeddingError("Cohere embedding response has no usable float embeddings")
        if not vector:
            raise EmbeddingError("Provider returned an empty embedding vector")
        vectors.append(vector)
    return _finalize_vectors(vectors, requested_dimensions)


def _finalize_vectors(
    vectors: list[list[float]],
    requested_dimensions: int | None,
) -> list[list[float]]:
    dimension: int | None = None
    normalized_vectors: list[list[float]] = []
    for vector in vectors:
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise EmbeddingError(
                f"Provider returned inconsistent embedding dimensions ({len(vector)} vs {dimension})"
            )
        if requested_dimensions is not None and len(vector) != requested_dimensions:
            raise EmbeddingError(
                f"Provider returned {len(vector)} dimensions but 'dimensions' requested "
                f"{requested_dimensions}"
            )
        normalized_vectors.append(normalize_vector(vector))
    return normalized_vectors


def _decode_base64_embedding(encoded: str) -> list[float]:
    text = encoded.strip()
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        try:
            translated = text.replace("-", "+").replace("_", "/")
            translated += "=" * (-len(translated) % 4)
            raw = base64.b64decode(translated, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise EmbeddingError("Embedding payload is not valid base64") from exc
    if not raw or len(raw) % 4 != 0:
        raise EmbeddingError(
            f"Base64 embedding payload has invalid byte length {len(raw)} "
            "(must be a non-zero multiple of 4)"
        )
    return np.frombuffer(raw, dtype="<f4").astype(float).tolist()


def normalize_vector(vector: list[float]) -> list[float]:
    """L2-normalize a vector and reject non-finite or zero vectors."""
    if not vector:
        raise EmbeddingError("Provider returned an empty embedding vector")
    values = np.asarray(vector, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise EmbeddingError("Provider returned a non-finite embedding value")
    norm = float(np.linalg.norm(values))
    if not math.isfinite(norm) or norm <= float(np.finfo(np.float32).eps):
        raise EmbeddingError("Provider returned a zero-norm embedding vector")
    normalized = (values / norm).astype(np.float32)
    if not np.all(np.isfinite(normalized)):
        raise EmbeddingError("Provider returned a non-finite embedding value")
    return normalized.tolist()


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, min(float(raw.strip()), 60.0))
    except ValueError:
        return None


def _truncate(text: str, limit: int = _ERROR_BODY_LIMIT) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _status_error_message(status_code: int, body: str, provider: str) -> str:
    detail = _truncate(body.strip()) or "<empty response body>"
    if status_code in (401, 403):
        hint = f" Check the API key and that provider '{provider}' / the endpoint match."
    elif status_code == 404:
        if provider == "cohere":
            hint = (
                " Check the Cohere v2 route (Foundry uses "
                "'/providers/cohere/v2/embed') and the model/deployment name."
            )
        else:
            hint = f" Check the endpoint route, deployment/model and provider '{provider}'."
    elif status_code == 429:
        hint = " The embedding service is rate-limiting requests; retry later or reduce batching."
    else:
        hint = ""
    return f"Embedding request failed with HTTP {status_code}: {detail}{hint}"


class EmbeddingClient:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        timeout = httpx.Timeout(
            cfg.request_timeout_secs,
            connect=min(15, cfg.request_timeout_secs),
        )
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "User-Agent": f"chinchilla-brain-flash-rag-mcp/{__version__}",
                cfg.auth_header_name: cfg.auth_header_value,
            },
        )

    def __enter__(self) -> EmbeddingClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def embed_all(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch_size = self.cfg.embed_batch_size
        if self.cfg.provider == "cohere":
            batch_size = min(batch_size, _TEXT_MAX_BATCH_SIZE)
        output: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            output.extend(
                self._embed_batch_http(
                    texts[start : start + batch_size],
                    input_type="search_document",
                )
            )
        return output

    def embed_one(self, text: str) -> list[float]:
        vectors = self._embed_batch_http([text], input_type="search_query")
        if not vectors:
            raise EmbeddingError("Embedding provider returned no vector")
        return vectors[0]

    def embed_images(self, data_urls: list[str]) -> list[list[float]]:
        """Embed JPEG data URLs through the configured image route."""
        if not data_urls:
            return []
        if self.cfg.image_endpoint is None:
            raise EmbeddingError(
                "Image indexing is enabled but no image embedding endpoint is configured"
            )
        output: list[list[float]] = []
        for batch in self._image_batches(data_urls):
            output.extend(self._embed_images_batch_http(batch))
        return output

    def _image_batches(self, data_urls: list[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        batch: list[str] = []
        batch_bytes = 0
        batch_limit = min(self.cfg.embed_batch_size, _IMAGE_MAX_BATCH_SIZE)
        for data_url in data_urls:
            if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
                raise EmbeddingError("Internal error: image input must be a data URL")
            if len(data_url) > IMAGE_REQUEST_MAX_BYTES:
                raise EmbeddingError(
                    "Prepared image exceeds the image embedding request payload limit"
                )
            if batch and (
                len(batch) >= batch_limit or batch_bytes + len(data_url) > IMAGE_REQUEST_MAX_BYTES
            ):
                batches.append(batch)
                batch = []
                batch_bytes = 0
            batch.append(data_url)
            batch_bytes += len(data_url)
        if batch:
            batches.append(batch)
        return batches

    def _request_body(
        self,
        texts: list[str],
        input_type: str = "search_document",
    ) -> dict[str, Any]:
        if self.cfg.provider == "cohere":
            body: dict[str, Any] = {
                "texts": texts,
                "input_type": input_type,
                "embedding_types": ["float"],
                "truncate": "END",
            }
            if self.cfg.send_model:
                body["model"] = self.cfg.model
            if self.cfg.dimensions is not None:
                body["output_dimension"] = self.cfg.dimensions
            return body

        body: dict[str, Any] = {"input": texts}
        if self.cfg.send_model:
            body["model"] = self.cfg.model
        if self.cfg.dimensions is not None:
            body["dimensions"] = self.cfg.dimensions
        return body

    def _embed_batch_http(
        self,
        texts: list[str],
        input_type: str = "search_document",
    ) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > self.cfg.embed_batch_size:
            raise EmbeddingError(
                f"Internal error: embedding batch has {len(texts)} inputs, "
                f"limit is {self.cfg.embed_batch_size}"
            )
        return self._post_embeddings(
            self.cfg.endpoint,
            self._request_body(texts, input_type=input_type),
            len(texts),
            self.cfg.endpoint_display,
        )

    def _embed_images_batch_http(self, data_urls: list[str]) -> list[list[float]]:
        if self.cfg.provider == "cohere":
            body: dict[str, Any] = {
                "inputs": [
                    {"content": [{"type": "image", "image": data_url}]} for data_url in data_urls
                ],
                "input_type": "search_document",
                "embedding_types": ["float"],
                "truncate": "END",
            }
            if self.cfg.send_model:
                body["model"] = self.cfg.model
            if self.cfg.dimensions is not None:
                body["output_dimension"] = self.cfg.dimensions
        else:
            body = {"input": [{"image": data_url} for data_url in data_urls]}
            if self.cfg.send_model:
                body["model"] = self.cfg.model
            if self.cfg.dimensions is not None:
                body["dimensions"] = self.cfg.dimensions
        endpoint = self.cfg.image_endpoint
        if endpoint is None:
            raise EmbeddingError(
                "Image indexing is enabled but no image embedding endpoint is configured"
            )
        return self._post_embeddings(
            endpoint,
            body,
            len(data_urls),
            self.cfg.image_endpoint_display or self.cfg.endpoint_display,
        )

    def _post_embeddings(
        self,
        endpoint: str,
        body: dict[str, Any],
        expected_count: int,
        endpoint_display: str,
    ) -> list[list[float]]:
        max_attempts = self.cfg.max_retries + 1
        last_error = "Embedding request failed"
        parse_response = (
            parse_cohere_embedding_response
            if self.cfg.provider == "cohere"
            else parse_embedding_response
        )
        for attempt in range(max_attempts):
            retry_after: float | None = None
            try:
                response = self._client.post(endpoint, json=body)
            except httpx.HTTPError as exc:
                last_error = f"Embedding request to {endpoint_display} failed: {exc}"
                if attempt + 1 < max_attempts:
                    self._sleep_before_retry(attempt, None)
                    continue
                raise EmbeddingError(last_error) from exc

            retry_after = _retry_after_seconds(response)
            if response.is_success:
                try:
                    return parse_response(response.text, expected_count, self.cfg.dimensions)
                except EmbeddingError as exc:
                    raise EmbeddingError(
                        f"Invalid embedding response from {endpoint_display} "
                        f"(model '{self.cfg.model}'): {exc}"
                    ) from exc

            message = _status_error_message(response.status_code, response.text, self.cfg.provider)
            if response.status_code in _RETRYABLE_STATUSES and attempt + 1 < max_attempts:
                last_error = message
                self._sleep_before_retry(attempt, retry_after)
                continue
            raise EmbeddingError(message)
        raise EmbeddingError(last_error)

    @staticmethod
    def _sleep_before_retry(attempt: int, retry_after: float | None) -> None:
        if retry_after is not None:
            delay = retry_after
        else:
            delay = min(0.5 * (2 ** min(attempt, 6)), 30.0)
        time.sleep(delay)
