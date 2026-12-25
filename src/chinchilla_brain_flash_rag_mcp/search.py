"""Hybrid semantic + BM25 retrieval against the LanceDB store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config
from .embedder import EmbeddingClient
from .errors import FlashRagError, NotInitialized
from .index import build, validate_index_model
from .store import Store

MAX_TOP_K = 100


def _validate_query(query: str, top_k: int) -> tuple[str, int]:
    query = query.strip()
    if not query:
        raise FlashRagError("Search query must not be empty")
    if top_k < 1:
        raise FlashRagError("top_k must be at least 1")
    return query, min(top_k, MAX_TOP_K)


def normalize_path_filter(cfg: Config, raw: str | None) -> str | None:
    if raw is None:
        return None
    normalized = raw.strip().replace("\\", "/")
    if not normalized:
        return None

    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
        for directory in cfg.directories:
            if resolved == directory.path or directory.path in resolved.parents:
                relative = resolved.relative_to(directory.path).as_posix()
                return (
                    f"{directory.name}/{relative}" if relative not in ("", ".") else directory.name
                )

    if normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    return normalized or None


def _round4(value: float) -> float:
    return round(value, 4)


def run_search(
    cfg: Config,
    query: str,
    top_k: int = 5,
    path_filter: str | None = None,
    vector_only: bool = False,
) -> dict[str, Any]:
    query, top_k = _validate_query(query, top_k)
    normalized_path = normalize_path_filter(cfg, path_filter)
    store = Store(cfg.data_dir)
    if not store.initialized():
        raise NotInitialized(
            "The index has not been built yet. Run 'chinchilla-brain-flash-rag-mcp index' first."
        )
    validate_index_model(cfg, store)
    mode = "vector" if vector_only else "hybrid"
    if store.count_rows() == 0:
        return {
            "query": query,
            "model": cfg.model,
            "mode": mode,
            "count": 0,
            "results": [],
        }

    with EmbeddingClient(cfg) as embedder:
        query_vector = embedder.embed_one(query)
    dimensions = store.vector_dimension()
    if len(query_vector) != dimensions:
        raise FlashRagError(
            f"Query embedding has {len(query_vector)} dimensions but the index uses "
            f"{dimensions}. Check the configured model and rebuild the index if it "
            "changed."
        )

    rows = store.search(
        query_vector,
        top_k,
        text_query=query if not vector_only else None,
        path_prefix=normalized_path,
        vector_only=vector_only,
    )
    results: list[dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        raw_score = (
            row.get("_relevance_score")
            if not vector_only
            else 1.0 - float(row.get("_distance", 1.0))
        )
        score = max(0.0, min(1.0, float(raw_score or 0.0)))
        page_value = row.get("page")
        page = None if page_value is None or int(page_value) < 0 else int(page_value)
        modality = str(row.get("modality") or "text")
        result: dict[str, Any] = {
            "rank": rank,
            "score": _round4(score),
            "file": str(row.get("file_path", "")),
            "section": str(row.get("section") or ""),
            "page": page,
            "start": int(row.get("start") or 0),
            "end": int(row.get("end") or 0),
            "text": str(row.get("text") or ""),
            "type": "image" if modality == "image" else "text",
        }
        if modality == "image":
            width = row.get("image_width")
            height = row.get("image_height")
            result["width"] = int(width) if width is not None else None
            result["height"] = int(height) if height is not None else None
        results.append(result)
    return {
        "query": query,
        "model": cfg.model,
        "mode": mode,
        "count": len(results),
        "results": results,
    }


def search_auto(
    cfg: Config,
    query: str,
    top_k: int = 5,
    path_filter: str | None = None,
    vector_only: bool = False,
    *,
    background: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check freshness and then search.

    Returns ``(response, auto_refresh_outcome)``.  If the index does not exist
    and ``auto_index`` is enabled, it is built first.  With ``background=True``
    an automatic refresh starts in a worker thread and the search uses the
    current snapshot.  The initial build is always synchronous.
    """
    _validate_query(query, top_k)
    store = Store(cfg.data_dir)
    if not store.initialized():
        if not cfg.auto_index:
            raise NotInitialized(
                "The index has not been built yet. Run 'chinchilla-brain-flash-rag-mcp index' first, "
                "or set auto_index=true in config.json."
            )
        stats = build(cfg, rebuild=False)
        response = run_search(cfg, query, top_k, path_filter, vector_only)
        return response, {
            "checked": False,
            "refreshed": True,
            "stale": True,
            "index_age_days": None,
            "updated": None,
            "stats": stats.as_dict(),
            "background": False,
            "refresh_started": False,
            "refresh_in_progress": False,
        }

    from .freshness import maybe_auto_refresh

    outcome = maybe_auto_refresh(cfg, background=background)
    response = run_search(cfg, query, top_k, path_filter, vector_only)
    return response, outcome
