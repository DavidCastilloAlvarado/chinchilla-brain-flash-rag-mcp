from __future__ import annotations

import base64
import json
import math
import struct

import pytest
from conftest import make_config

from chinchilla_brain_flash_rag_mcp.embedder import (
    EmbeddingClient,
    parse_cohere_embedding_response,
    parse_embedding_response,
)
from chinchilla_brain_flash_rag_mcp.errors import EmbeddingError


def test_parse_json_and_base64_embeddings():
    encoded = base64.urlsafe_b64encode(struct.pack("<2f", 3.0, 4.0)).decode().rstrip("=")
    body = json.dumps(
        {
            "data": [
                {"index": 1, "embedding": encoded},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }
    )
    vectors = parse_embedding_response(body, 2, 2)
    assert vectors[0] == pytest.approx([1.0, 0.0])
    assert vectors[1] == pytest.approx([0.6, 0.8])


def test_parse_embeddings_rejects_invalid_payloads():
    with pytest.raises(EmbeddingError, match="Expected 2 embeddings"):
        parse_embedding_response(json.dumps({"data": []}), 2, None)
    with pytest.raises(EmbeddingError, match="non-contiguous"):
        parse_embedding_response(
            json.dumps(
                {
                    "data": [
                        {"index": 2, "embedding": [1.0, 0.0]},
                        {"index": 0, "embedding": [0.0, 1.0]},
                    ]
                }
            ),
            2,
            None,
        )
    with pytest.raises(EmbeddingError, match="inconsistent embedding dimensions"):
        parse_embedding_response(
            json.dumps(
                {
                    "data": [
                        {"index": 0, "embedding": [1.0, 0.0]},
                        {"index": 1, "embedding": [1.0]},
                    ]
                }
            ),
            2,
            None,
        )
    with pytest.raises(EmbeddingError, match="zero-norm"):
        parse_embedding_response(
            json.dumps({"data": [{"index": 0, "embedding": [0.0, 0.0]}]}),
            1,
            None,
        )
    with pytest.raises(EmbeddingError, match="non-finite"):
        parse_embedding_response(
            json.dumps({"data": [{"index": 0, "embedding": [math.nan, 1.0]}]}),
            1,
            None,
        )
    with pytest.raises(EmbeddingError, match="not valid base64"):
        parse_embedding_response(
            json.dumps({"data": [{"index": 0, "embedding": "not-base64!"}]}),
            1,
            None,
        )


def test_parse_cohere_float_embeddings():
    vectors = parse_cohere_embedding_response(
        json.dumps({"embeddings": {"float": [[3.0, 4.0], [1.0, 0.0]]}}),
        2,
        2,
    )
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([1.0, 0.0])
    with pytest.raises(EmbeddingError, match="Expected 2 embeddings"):
        parse_cohere_embedding_response(
            json.dumps({"embeddings": {"float": [[1.0, 0.0]]}}),
            2,
            None,
        )


def test_embedding_client_batches_authenticates_and_retries(
    tmp_path, embedding_server, monkeypatch
):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="openai_compatible",
        max_retries=2,
        embed_batch_size=2,
        request_timeout_secs=5,
    )
    embedding_server.state.fail_next = 1
    sleeps: list[float] = []
    monkeypatch.setattr(
        "chinchilla_brain_flash_rag_mcp.embedder.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )
    with EmbeddingClient(cfg) as client:
        vectors = client.embed_all(["one", "two", "three"])

    assert len(vectors) == 3
    assert all(len(vector) == cfg.dimensions for vector in vectors)
    assert len(sleeps) == 1
    assert len(embedding_server.requests) == 3
    first = embedding_server.requests[0]
    assert first["path"] == "/v1/embeddings"
    assert first["headers"]["authorization"] == "Bearer test-secret"
    assert first["body"]["model"] == "test-embedding"
    assert first["body"]["input"] == ["one", "two"]
    assert first["body"]["dimensions"] == cfg.dimensions
    assert embedding_server.requests[-1]["body"]["input"] == ["three"]


def test_embedding_client_does_not_retry_client_errors(tmp_path, embedding_server, monkeypatch):
    cfg = make_config(
        tmp_path,
        embedding_server,
        max_retries=3,
        request_timeout_secs=5,
    )
    embedding_server.state.fail_next = 1
    embedding_server.state.fail_status = 401
    monkeypatch.setattr("chinchilla_brain_flash_rag_mcp.embedder.time.sleep", lambda seconds: None)
    with EmbeddingClient(cfg) as client:
        with pytest.raises(EmbeddingError, match="HTTP 401"):
            client.embed_one("hello")
    assert len(embedding_server.requests) == 1


def test_embedding_client_image_batches_and_endpoint(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="azure_foundry",
        endpoint=f"{embedding_server.root_url}/models",
        model="embed-v5.0-pro",
        index_images=True,
        embed_batch_size=1,
    )
    data_url = "data:image/jpeg;base64," + base64.b64encode(b"fake-jpeg").decode()
    with EmbeddingClient(cfg) as client:
        vectors = client.embed_images([data_url, data_url])

    assert len(vectors) == 2
    assert all(len(vector) == cfg.dimensions for vector in vectors)
    image_requests = [
        request
        for request in embedding_server.requests
        if request["path"] == "/models/images/embeddings?api-version=2024-05-01-preview"
    ]
    assert len(image_requests) == 2
    for request in image_requests:
        assert request["headers"]["api-key"] == "test-secret"
        assert request["body"]["model"] == "embed-v5.0-pro"
        assert request["body"]["dimensions"] == cfg.dimensions
        assert request["body"]["input"] == [{"image": data_url}]


def test_image_embedding_requires_endpoint(tmp_path, embedding_server):
    cfg = make_config(tmp_path, embedding_server, index_images=False)
    with EmbeddingClient(cfg) as client:
        with pytest.raises(EmbeddingError, match="no image embedding endpoint"):
            client.embed_images(["data:image/jpeg;base64,AAAA"])


def test_image_batches_are_capped_at_provider_limit(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="azure_foundry",
        endpoint=f"{embedding_server.root_url}/models",
        model="embed-v5.0-pro",
        index_images=True,
        embed_batch_size=2048,
    )
    data_urls = [
        "data:image/jpeg;base64," + base64.b64encode(f"fake-{index}".encode()).decode()
        for index in range(100)
    ]
    with EmbeddingClient(cfg) as client:
        vectors = client.embed_images(data_urls)

    assert len(vectors) == 100
    image_requests = [
        request
        for request in embedding_server.requests
        if request["path"] == "/models/images/embeddings?api-version=2024-05-01-preview"
    ]
    assert [len(request["body"]["input"]) for request in image_requests] == [96, 4]


def test_cohere_v2_text_query_and_image_request_shapes(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="cohere",
        endpoint=f"{embedding_server.root_url}/providers/cohere/v2",
        model="Cohere-Embed-V5-Fast",
        index_images=True,
        embed_batch_size=2,
    )
    data_url = "data:image/jpeg;base64," + base64.b64encode(b"fake-jpeg").decode()
    with EmbeddingClient(cfg) as client:
        documents = client.embed_all(["doc one", "doc two"])
        query = client.embed_one("find the red image")
        images = client.embed_images([data_url])

    assert len(documents) == 2
    assert len(query) == cfg.dimensions
    assert len(images) == 1
    request_by_kind = {
        "document": embedding_server.requests[0],
        "query": embedding_server.requests[1],
        "image": embedding_server.requests[2],
    }
    for request in request_by_kind.values():
        assert request["path"] == "/providers/cohere/v2/embed"
        assert request["headers"]["authorization"] == "Bearer test-secret"
        assert request["body"]["model"] == "Cohere-Embed-V5-Fast"
        assert request["body"]["embedding_types"] == ["float"]
        assert request["body"]["output_dimension"] == cfg.dimensions
        assert request["body"]["truncate"] == "END"

    assert request_by_kind["document"]["body"]["texts"] == ["doc one", "doc two"]
    assert request_by_kind["document"]["body"]["input_type"] == "search_document"
    assert request_by_kind["query"]["body"]["texts"] == ["find the red image"]
    assert request_by_kind["query"]["body"]["input_type"] == "search_query"
    assert request_by_kind["image"]["body"]["inputs"] == [
        {"content": [{"type": "image", "image": data_url}]}
    ]
    assert request_by_kind["image"]["body"]["input_type"] == "search_document"


def test_cohere_text_batches_are_capped_at_provider_limit(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        provider="cohere",
        endpoint=f"{embedding_server.root_url}/providers/cohere/v2",
        model="Cohere-Embed-V5-Fast",
        embed_batch_size=2048,
    )
    with EmbeddingClient(cfg) as client:
        vectors = client.embed_all([f"text {index}" for index in range(100)])

    assert len(vectors) == 100
    text_requests = [request for request in embedding_server.requests if "texts" in request["body"]]
    assert [len(request["body"]["texts"]) for request in text_requests] == [96, 4]
    assert all(request["body"]["input_type"] == "search_document" for request in text_requests)
