from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
from conftest import make_config

from chinchilla_brain_flash_rag_mcp import freshness
from chinchilla_brain_flash_rag_mcp.config import ConfigError
from chinchilla_brain_flash_rag_mcp.errors import NotInitialized
from chinchilla_brain_flash_rag_mcp.freshness import (
    background_refresh_running,
    check_freshness_and_refresh,
    freshness_state,
)
from chinchilla_brain_flash_rag_mcp.index import build, refresh
from chinchilla_brain_flash_rag_mcp.report import build_report, status_info
from chinchilla_brain_flash_rag_mcp.search import run_search, search_auto
from chinchilla_brain_flash_rag_mcp.store import Store


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_build_status_report_and_search(tmp_path, embedding_server):
    project = tmp_path / "project"
    cfg = make_config(project, embedding_server)
    documents = project / "documents"
    (documents / "guide.md").write_text(
        "# Guide\n\n"
        "## Alpha\n\n"
        "The xylophone is documented here. Alpha beta gamma.\n\n"
        "## Beta\n\n"
        "Beta content only.\n",
        encoding="utf-8",
    )
    (documents / "notes.txt").write_text(
        "Plain notes about omega and alpha.\n",
        encoding="utf-8",
    )
    nested = documents / "nested"
    nested.mkdir()
    (nested / "deep.md").write_text(
        "# Deep\n\nA deep section about telescopes.\n",
        encoding="utf-8",
    )
    (documents / ".hidden.md").write_text("hidden text", encoding="utf-8")
    junk = documents / "node_modules"
    junk.mkdir()
    (junk / "ignored.md").write_text("ignored text", encoding="utf-8")
    (documents / "empty.txt").write_text("", encoding="utf-8")
    (documents / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    before = status_info(cfg)
    assert before["initialized"] is False
    assert not (project / "data").exists()

    stats = build(cfg)
    assert stats.files_added == 3
    assert stats.chunks_added > 0
    assert stats.skipped == ["documents/empty.txt: empty file"]

    info = status_info(cfg)
    assert info["initialized"] is True
    assert info["model"] == "test-embedding"
    assert info["dim"] == embedding_server.dimension
    assert info["files_indexed"] == 3
    assert info["chunks"] == stats.chunks_added
    assert info["total_tokens"] > 0
    assert info["directories"][0]["name"] == "documents"

    report = build_report(cfg)
    assert report["files_indexed"] == 3
    assert report["files_unindexed"] == 2
    assert report["by_dir"]["documents/"]["files"] == 3
    assert [entry["file"] for entry in report["by_file"]][0] == "documents/guide.md"
    reasons = {entry["file"]: entry["reason"] for entry in report["unindexed"]}
    assert reasons == {
        "documents/empty.txt": "empty file",
        "documents/image.png": "image indexing disabled (index_images=false)",
    }
    assert report["index_bytes"] > 0

    response = run_search(cfg, "xylophone", top_k=3)
    assert response["query"] == "xylophone"
    assert response["model"] == "test-embedding"
    assert response["mode"] == "hybrid"
    assert response["count"] == len(response["results"]) <= 3
    assert response["results"]
    top = response["results"][0]
    assert top["file"] == "documents/guide.md"
    assert top["section"] == "Guide > Alpha"
    assert top["page"] is None
    assert top["rank"] == 1
    assert 0.0 <= top["score"] <= 1.0
    assert "xylophone" in top["text"]

    filtered = run_search(cfg, "xylophone", top_k=5, path_filter="documents/guide.md")
    assert filtered["count"] >= 1
    assert all(result["file"] == "documents/guide.md" for result in filtered["results"])

    absolute = run_search(
        cfg,
        "xylophone",
        top_k=5,
        path_filter=str((documents / "guide.md").resolve()),
    )
    assert absolute["count"] >= 1
    assert all(result["file"] == "documents/guide.md" for result in absolute["results"])

    vector = run_search(cfg, "xylophone", top_k=3, vector_only=True)
    assert vector["mode"] == "vector"
    assert vector["count"] >= 1
    assert all("rank" in result for result in vector["results"])


def test_incremental_refresh_manifest_and_auto_freshness(tmp_path, embedding_server):
    project = tmp_path / "project"
    cfg = make_config(project, embedding_server)
    documents = project / "documents"
    guide = documents / "guide.md"
    guide.write_text("# Guide\n\nStable content.\n", encoding="utf-8")
    (documents / "notes.txt").write_text("Plain notes.\n", encoding="utf-8")
    build(cfg)

    requests_before = len(embedding_server.requests)
    unchanged = refresh(cfg)
    assert unchanged.files_unchanged == 2
    assert unchanged.files_added == 0
    assert unchanged.files_updated == 0
    assert unchanged.chunks_added == 0
    assert len(embedding_server.requests) == requests_before

    guide.write_text("# Guide\n\nUpdated content with prism.\n", encoding="utf-8")
    updated = refresh(cfg)
    assert updated.files_updated == 1
    assert updated.files_unchanged == 1
    assert updated.chunks_added > 0
    assert updated.chunks_removed > 0
    assert len(embedding_server.requests) > requests_before
    assert any(
        result["file"] == "documents/guide.md"
        for result in run_search(cfg, "prism", top_k=5)["results"]
    )

    added = documents / "added.md"
    added.write_text("# Added\n\nA new beacon document.\n", encoding="utf-8")
    added_stats = refresh(cfg)
    assert added_stats.files_added == 1
    assert any(
        result["file"] == "documents/added.md"
        for result in run_search(cfg, "beacon", top_k=5)["results"]
    )

    (documents / "notes.txt").unlink()
    removed = refresh(cfg)
    assert removed.files_removed == 1
    assert removed.chunks_removed > 0
    assert all(
        result["file"] != "documents/notes.txt"
        for result in run_search(cfg, "notes", top_k=10)["results"]
    )

    store = Store(cfg.data_dir)
    meta = store.load_meta()
    meta["updated"] = (datetime.now(UTC) - timedelta(days=8)).isoformat(timespec="seconds")
    store.save_meta(meta)
    added.write_text("# Added\n\nA new beacon document with sapphire.\n", encoding="utf-8")

    response, outcome = search_auto(cfg, "sapphire", top_k=5)
    assert outcome["checked"] is True
    assert outcome["refreshed"] is True
    assert outcome["stale"] is True
    assert outcome["stats"]["files_updated"] == 1
    assert any(result["file"] == "documents/added.md" for result in response["results"])

    _, second_outcome = search_auto(cfg, "sapphire", top_k=5)
    assert second_outcome["checked"] is False
    assert second_outcome["refreshed"] is False

    fresh = check_freshness_and_refresh(cfg, 3)
    assert fresh["db_fresh"] is True
    assert fresh["refreshed"] is False

    meta = store.load_meta()
    meta["updated"] = (datetime.now(UTC) - timedelta(days=5)).isoformat(timespec="seconds")
    store.save_meta(meta)
    stale = check_freshness_and_refresh(cfg, 3)
    assert stale["refreshed"] is True
    assert stale["stats"] is not None


def test_background_auto_refresh_does_not_block_queries(tmp_path, embedding_server, monkeypatch):
    project = tmp_path / "background"
    cfg = make_config(
        project,
        embedding_server,
        auto_refresh_check_interval_hours=0,
    )
    documents = project / "documents"
    guide = documents / "guide.md"
    guide.write_text("# Guide\n\nStable content.\n", encoding="utf-8")
    build(cfg)

    store = Store(cfg.data_dir)
    meta = store.load_meta()
    meta["updated"] = (datetime.now(UTC) - timedelta(days=8)).isoformat(timespec="seconds")
    store.save_meta(meta)
    guide.write_text("# Guide\n\nFresh sapphire content.\n", encoding="utf-8")

    started = threading.Event()
    release = threading.Event()
    calls: list[object] = []
    original_refresh = freshness.refresh

    def gated_refresh(current_cfg):
        calls.append(current_cfg)
        started.set()
        if not release.wait(5):
            raise RuntimeError("test gate timed out")
        return original_refresh(current_cfg)

    monkeypatch.setattr(freshness, "refresh", gated_refresh)

    try:
        begin = time.monotonic()
        _, outcome = search_auto(cfg, "sapphire", background=True)
        assert time.monotonic() - begin < 2.0
        assert outcome["background"] is True
        assert outcome["refresh_started"] is True
        assert outcome["refreshed"] is False
        assert outcome["refresh_in_progress"] is True

        assert started.wait(5)
        assert background_refresh_running(cfg)
        assert status_info(cfg)["freshness"]["refreshing"] is True

        begin = time.monotonic()
        stale = run_search(cfg, "sapphire", top_k=3)
        assert time.monotonic() - begin < 2.0
        assert all("sapphire" not in result["text"] for result in stale["results"])

        _, second = search_auto(cfg, "sapphire", background=True)
        assert second["refresh_started"] is False
        assert second["refresh_in_progress"] is True
        assert len(calls) == 1
    finally:
        release.set()
        _wait_until(lambda: not background_refresh_running(cfg))

    state = freshness_state(cfg)
    assert state is not None
    assert state["refreshed"] is True
    assert state["stale"] is False
    assert state["refreshing"] is False
    assert state["last_error"] is None
    assert state["last_refresh_finished"] is not None
    fresh = run_search(cfg, "sapphire", top_k=3)
    assert any("sapphire" in result["text"] for result in fresh["results"])


def test_background_refresh_failure_is_recorded(tmp_path, embedding_server, monkeypatch):
    project = tmp_path / "background-failure"
    cfg = make_config(project, embedding_server)
    documents = project / "documents"
    (documents / "guide.md").write_text("# Guide\n\nStable content.\n", encoding="utf-8")
    build(cfg)

    store = Store(cfg.data_dir)
    meta = store.load_meta()
    meta["updated"] = (datetime.now(UTC) - timedelta(days=8)).isoformat(timespec="seconds")
    store.save_meta(meta)

    def failing_refresh(current_cfg):
        raise RuntimeError(f"provider unavailable ({current_cfg.api_key})")

    monkeypatch.setattr(freshness, "refresh", failing_refresh)
    response, outcome = search_auto(cfg, "content", background=True)
    assert response["count"] >= 1
    assert outcome["refresh_started"] is True
    assert _wait_until(lambda: not background_refresh_running(cfg))

    state = freshness_state(cfg)
    assert state is not None
    assert state["refreshed"] is False
    assert state["stale"] is True
    assert state["refreshing"] is False
    assert "provider unavailable" in state["last_error"]
    assert "test-secret" not in state["last_error"]
    assert run_search(cfg, "content", top_k=3)["count"] >= 1


def test_model_mismatch_auto_index_and_empty_index(tmp_path, embedding_server):
    project = tmp_path / "mismatch"
    cfg = make_config(project, embedding_server)
    (project / "documents" / "a.md").write_text("# A\n\nContent.\n", encoding="utf-8")
    build(cfg)

    changed_model = make_config(project, embedding_server, model="different-model")
    with pytest.raises(ConfigError, match="built with model"):
        run_search(changed_model, "content")
    with pytest.raises(ConfigError, match="built with model"):
        refresh(changed_model)

    changed_dimensions = make_config(project, embedding_server, dimensions=8)
    with pytest.raises(ConfigError, match="dimensions"):
        refresh(changed_dimensions)

    auto_project = tmp_path / "auto"
    auto_cfg = make_config(auto_project, embedding_server, auto_index=True)
    (auto_project / "documents" / "auto.md").write_text(
        "# Auto\n\nAutomatically indexed content.\n", encoding="utf-8"
    )
    response, outcome = search_auto(auto_cfg, "automatically", top_k=3)
    assert outcome["checked"] is False
    assert outcome["refreshed"] is True
    assert outcome["stats"]["files_added"] == 1
    assert response["count"] >= 1
    assert response["results"][0]["file"] == "documents/auto.md"

    empty_project = tmp_path / "empty"
    empty_cfg = make_config(empty_project, embedding_server)
    build(empty_cfg)
    empty_response = run_search(empty_cfg, "anything", top_k=3)
    assert empty_response["count"] == 0
    assert empty_response["results"] == []

    missing_project = tmp_path / "missing"
    missing_cfg = make_config(missing_project, embedding_server)
    with pytest.raises(NotInitialized):
        run_search(missing_cfg, "anything")
