from __future__ import annotations

import base64
import io

import pytest
from conftest import make_config, write_config
from PIL import Image

from chinchilla_brain_flash_rag_mcp.config import Config, load_config
from chinchilla_brain_flash_rag_mcp.images import prepare_image
from chinchilla_brain_flash_rag_mcp.index import build, refresh
from chinchilla_brain_flash_rag_mcp.report import build_report, status_info
from chinchilla_brain_flash_rag_mcp.search import run_search
from chinchilla_brain_flash_rag_mcp.store import Store


def _write_image(path, color: tuple[int, int, int], size: tuple[int, int], *, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format=fmt)


def _foundry_config(
    project,
    embedding_server,
    *,
    index_images: bool = True,
) -> Config:
    return make_config(
        project,
        embedding_server,
        provider="azure_foundry",
        endpoint=f"{embedding_server.root_url}/models",
        model="embed-v5.0-pro",
        index_images=index_images,
    )


def _decode_image(data_url: str) -> Image.Image:
    header, encoded = data_url.split(",", 1)
    assert header == "data:image/jpeg;base64"
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def test_prepare_image_downscales_and_reencodes(tmp_path, embedding_server):
    cfg = make_config(
        tmp_path,
        embedding_server,
        index_images=True,
        image_endpoint="https://embed.example.test/images/embeddings",
        image_max_dimension=512,
        image_jpeg_quality=80,
    )
    source = tmp_path / "large.png"
    _write_image(source, (220, 30, 30), (2000, 1000), fmt="PNG")
    original = source.read_bytes()

    prepared = prepare_image(source, cfg)

    assert prepared.source_width == 2000
    assert prepared.source_height == 1000
    assert prepared.width == 512
    assert prepared.height == 256
    assert prepared.quality == 80
    assert prepared.encoded_bytes <= 5_000_000
    assert source.read_bytes() == original
    with _decode_image(prepared.data_url) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        assert image.size == (512, 256)
        assert image.getpixel((0, 0)) == (220, 30, 30)


def test_image_index_search_status_and_report(tmp_path, embedding_server):
    project = tmp_path / "images"
    cfg = _foundry_config(project, embedding_server)
    documents = project / "documents"
    _write_image(documents / "crimson.png", (220, 30, 30), (1600, 1200), fmt="PNG")
    _write_image(documents / "cobalt.jpg", (20, 40, 220), (800, 600), fmt="JPEG")
    (documents / "notes.md").write_text("# Notes\n\nalpha text content\n", encoding="utf-8")

    stats = build(cfg)
    assert stats.files_added == 3
    assert stats.skipped == []
    assert stats.chunks_added == 3

    request_paths = [request["path"] for request in embedding_server.requests]
    assert "/models/embeddings?api-version=2024-05-01-preview" in request_paths
    image_requests = [
        request
        for request in embedding_server.requests
        if request["path"] == "/models/images/embeddings?api-version=2024-05-01-preview"
    ]
    assert len(image_requests) == 1
    image_request = image_requests[0]
    assert image_request["headers"]["api-key"] == "test-secret"
    body = image_request["body"]
    assert body["model"] == "embed-v5.0-pro"
    assert body["dimensions"] == embedding_server.dimension
    assert len(body["input"]) == 2
    assert all(item["image"].startswith("data:image/jpeg;base64,") for item in body["input"])

    sent_sizes = []
    for item in body["input"]:
        with _decode_image(item["image"]) as image:
            assert image.format == "JPEG"
            sent_sizes.append(image.size)
    assert sorted(sent_sizes) == [(800, 600), (1024, 768)]
    with Image.open(documents / "crimson.png") as source:
        assert source.size == (1600, 1200)

    info = status_info(cfg)
    assert info["initialized"] is True
    assert info["files_indexed"] == 3
    assert info["images_indexed"] == 2
    assert info["index_images"] is True
    assert info["image_endpoint"] == (
        f"{embedding_server.root_url}/models/images/embeddings?api-version=2024-05-01-preview"
    )

    report = build_report(cfg)
    assert report["files_indexed"] == 3
    assert report["images_indexed"] == 2
    assert report["files_unindexed"] == 0
    assert report["by_dir"]["documents/"]["images"] == 2
    by_file = {entry["file"]: entry for entry in report["by_file"]}
    assert by_file["documents/crimson.png"]["type"] == "image"
    assert by_file["documents/notes.md"]["type"] == "text"

    red = run_search(cfg, "red", top_k=5, vector_only=True)
    assert red["count"] >= 1
    top = red["results"][0]
    assert top["file"] == "documents/crimson.png"
    assert top["type"] == "image"
    assert top["width"] == 1600
    assert top["height"] == 1200
    assert top["text"] == "Image: documents/crimson.png"
    assert top["section"] == ""
    assert top["page"] is None
    assert top["start"] == 0
    assert top["end"] == 0
    assert top["score"] == pytest.approx(1.0, abs=0.001)

    blue = run_search(cfg, "blue", top_k=5, vector_only=True)
    assert blue["results"][0]["file"] == "documents/cobalt.jpg"

    hybrid = run_search(cfg, "red", top_k=5)
    assert hybrid["mode"] == "hybrid"
    assert hybrid["results"][0]["file"] == "documents/crimson.png"

    filtered = run_search(cfg, "red", top_k=5, path_filter="documents/crimson.png")
    assert filtered["count"] == 1
    assert filtered["results"][0]["file"] == "documents/crimson.png"

    text_result = run_search(cfg, "alpha", top_k=5, vector_only=True)["results"][0]
    assert text_result["file"] == "documents/notes.md"
    assert text_result["type"] == "text"
    assert "width" not in text_result
    assert "height" not in text_result


def test_image_refresh_update_and_disable(tmp_path, embedding_server):
    project = tmp_path / "refresh-images"
    cfg = _foundry_config(project, embedding_server)
    image_path = project / "documents" / "crimson.png"
    _write_image(image_path, (220, 30, 30), (800, 600), fmt="PNG")

    build(cfg)
    before = run_search(cfg, "blue", top_k=5, vector_only=True)["results"][0]
    assert before["file"] == "documents/crimson.png"
    assert before["score"] < 0.999

    _write_image(image_path, (20, 40, 220), (800, 600), fmt="PNG")
    updated = refresh(cfg)
    assert updated.files_updated == 1
    assert updated.files_removed == 0
    assert updated.chunks_removed == 1
    assert updated.chunks_added == 1
    after = run_search(cfg, "blue", top_k=5, vector_only=True)["results"][0]
    assert after["file"] == "documents/crimson.png"
    assert after["score"] == pytest.approx(1.0, abs=0.001)

    config_path = write_config(
        project,
        embedding_server,
        provider="azure_foundry",
        endpoint=f"{embedding_server.root_url}/models",
        model="embed-v5.0-pro",
        index_images=False,
    )
    disabled_cfg = load_config(config_path)
    removed = refresh(disabled_cfg)
    assert removed.files_removed == 1
    assert removed.chunks_removed == 1
    info = status_info(disabled_cfg)
    assert info["files_indexed"] == 0
    assert info["images_indexed"] == 0
    assert info["index_images"] is False
    report = build_report(disabled_cfg)
    assert report["files_unindexed"] == 1
    assert report["unindexed"][0]["reason"] == "image indexing disabled (index_images=false)"


def test_invalid_image_is_skipped(tmp_path, embedding_server):
    project = tmp_path / "bad-image"
    cfg = _foundry_config(project, embedding_server)
    (project / "documents").mkdir(parents=True, exist_ok=True)
    (project / "documents" / "bad.png").write_bytes(b"not an image")

    stats = build(cfg)
    assert stats.files_added == 0
    assert stats.chunks_added == 0
    assert len(stats.skipped) == 1
    assert "bad.png: cannot decode image" in stats.skipped[0]
    assert status_info(cfg)["images_indexed"] == 0
    report = build_report(cfg)
    assert report["files_unindexed"] == 1
    assert report["unindexed"][0]["reason"] == "image could not be decoded, resized, or embedded"
    assert run_search(cfg, "red")["count"] == 0


def test_refresh_migrates_text_only_schema_for_images(tmp_path, embedding_server):
    project = tmp_path / "migrate"
    cfg = _foundry_config(project, embedding_server, index_images=False)
    documents = project / "documents"
    (documents / "notes.md").write_text("# Notes\n\nalpha text\n", encoding="utf-8")
    build(cfg)

    store = Store(cfg.data_dir)
    store.table.drop_columns(["modality", "image_width", "image_height"])
    store.update_meta(schema_version=1)
    assert "modality" not in store.table.schema.names

    config_path = write_config(
        project,
        embedding_server,
        provider="azure_foundry",
        endpoint=f"{embedding_server.root_url}/models",
        model="embed-v5.0-pro",
        index_images=True,
    )
    image_cfg = load_config(config_path)
    _write_image(documents / "crimson.png", (220, 30, 30), (800, 600), fmt="PNG")
    stats = refresh(image_cfg)
    assert stats.files_added == 1

    migrated = Store(image_cfg.data_dir)
    assert "modality" in migrated.table.schema.names
    assert "image_width" in migrated.table.schema.names
    assert "image_height" in migrated.table.schema.names
    result = run_search(image_cfg, "red", top_k=5, vector_only=True)["results"][0]
    assert result["file"] == "documents/crimson.png"
    assert result["type"] == "image"


def test_cohere_v2_image_index_and_search(tmp_path, embedding_server):
    project = tmp_path / "cohere"
    cfg = make_config(
        project,
        embedding_server,
        provider="cohere",
        endpoint=f"{embedding_server.root_url}/providers/cohere/v2",
        model="Cohere-Embed-V5-Fast",
        index_images=True,
    )
    documents = project / "documents"
    _write_image(documents / "crimson.png", (220, 30, 30), (800, 600), fmt="PNG")
    _write_image(documents / "cobalt.png", (20, 40, 220), (800, 600), fmt="PNG")

    stats = build(cfg)
    assert stats.files_added == 2
    image_requests = [
        request for request in embedding_server.requests if "inputs" in request["body"]
    ]
    assert len(image_requests) == 1
    assert image_requests[0]["path"] == "/providers/cohere/v2/embed"
    assert image_requests[0]["headers"]["authorization"] == "Bearer test-secret"
    assert image_requests[0]["body"]["input_type"] == "search_document"

    result = run_search(cfg, "red", top_k=5, vector_only=True)["results"][0]
    assert result["file"] == "documents/crimson.png"
    assert result["type"] == "image"
    query_requests = [
        request
        for request in embedding_server.requests
        if request["body"].get("input_type") == "search_query"
    ]
    assert query_requests[-1]["body"]["texts"] == ["red"]
