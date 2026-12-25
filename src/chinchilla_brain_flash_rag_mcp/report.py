"""Index status and aggregate report structures used by the CLI and MCP tools."""

from __future__ import annotations

from typing import Any

from . import __version__
from .config import IMAGE_SUFFIXES, SUPPORTED_SUFFIXES, Config
from .errors import NotInitialized
from .freshness import freshness_state, index_age_days
from .pdf import extract_pdf_pages
from .scanner import scan_for_report
from .store import Store
from .utils import round2


def _directory_key(file_key: str) -> str:
    if "/" in file_key:
        return file_key.split("/", 1)[0] + "/"
    return "(root)"


def status_info(cfg: Config) -> dict[str, Any]:
    """Return status without creating a database when no index exists."""
    store = Store(cfg.data_dir)
    has_table = store.exists()
    meta = store.load_meta() if has_table else {}
    initialized = bool(has_table and meta.get("initialized"))
    counts = store.counts() if has_table else {"files": 0, "images": 0, "chunks": 0, "tokens": 0}
    age = index_age_days(meta)
    dim_value = meta.get("dim")
    dim = int(dim_value) if isinstance(dim_value, int) and dim_value > 0 else None
    freshness = freshness_state(cfg)
    if freshness is not None and freshness.get("index_age_days") is not None:
        freshness = dict(freshness)
        freshness["index_age_days"] = round2(float(freshness["index_age_days"]))

    model = meta.get("model")
    if model is None and initialized:
        model = cfg.model
    return {
        "initialized": initialized,
        "version": __version__,
        "model": model,
        "configured_model": cfg.model,
        "provider": meta.get("provider"),
        "configured_provider": cfg.provider,
        "endpoint": cfg.endpoint_display,
        "dim": dim,
        "files_indexed": counts["files"],
        "images_indexed": counts["images"],
        "chunks": counts["chunks"],
        "total_tokens": counts["tokens"],
        "created": meta.get("created"),
        "updated": meta.get("updated"),
        "index_age_days": round2(age) if age is not None else None,
        "freshness": freshness,
        "directories": [
            {"name": directory.name, "path": str(directory.path)} for directory in cfg.directories
        ],
        "data_dir": str(cfg.data_dir),
        "auto_index": cfg.auto_index,
        "auto_refresh_background": cfg.auto_refresh_background,
        "index_images": cfg.index_images,
        "image_endpoint": cfg.image_endpoint_display,
        "image_max_dimension": cfg.image_max_dimension,
        "image_jpeg_quality": cfg.image_jpeg_quality,
        "chunk_max_tokens": cfg.chunk_max_tokens,
        "chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "vector_index": cfg.vector_index,
    }


def build_report(cfg: Config) -> dict[str, Any]:
    store = Store(cfg.data_dir)
    if not store.initialized():
        raise NotInitialized(
            "The index has not been built yet. Run 'chinchilla-brain-flash-rag-mcp index' first."
        )
    meta = store.load_meta()
    counts = store.counts()
    file_stats = store.file_stats()

    by_dir: dict[str, dict[str, int]] = {}
    for entry in file_stats:
        key = _directory_key(entry["file"])
        bucket = by_dir.setdefault(key, {"files": 0, "images": 0, "chunks": 0, "tokens": 0})
        bucket["files"] += 1
        if entry.get("type") == "image":
            bucket["images"] += 1
        bucket["chunks"] += entry["chunks"]
        bucket["tokens"] += entry["tokens"]

    by_file = sorted(
        file_stats,
        key=lambda entry: (-entry["tokens"], entry["file"]),
    )
    indexed_paths = {entry["file"] for entry in file_stats}

    discovered, warnings = scan_for_report(cfg)
    unindexed: list[dict[str, str]] = []
    for file in discovered:
        if file.key in indexed_paths:
            continue
        if file.suffix in IMAGE_SUFFIXES:
            if not cfg.index_images:
                reason = "image indexing disabled (index_images=false)"
            elif file.size == 0:
                reason = "empty file"
            elif file.size > cfg.image_max_file_bytes:
                reason = f"{file.size} bytes exceeds {cfg.image_max_file_bytes} limit"
            else:
                reason = "image could not be decoded, resized, or embedded"
        elif file.suffix not in SUPPORTED_SUFFIXES:
            reason = f"unsupported suffix {file.suffix if file.suffix else '(none)'}"
        elif file.size == 0:
            reason = "empty file"
        elif file.size > cfg.max_file_bytes:
            reason = f"{file.size} bytes exceeds {cfg.max_file_bytes} limit"
        elif file.suffix == ".pdf":
            extraction = extract_pdf_pages(file.path)
            reason = extraction.skipped[0] if extraction.skipped else "no extractable text"
        else:
            reason = "skipped (undecodable, unreadable, or no chunkable content)"
        unindexed.append({"file": file.key, "reason": reason})

    dim_value = meta.get("dim")
    dim = int(dim_value) if isinstance(dim_value, int) and dim_value > 0 else None
    return {
        "model": meta.get("model"),
        "dim": dim,
        "created": meta.get("created"),
        "updated": meta.get("updated"),
        "files_indexed": len(by_file),
        "images_indexed": counts["images"],
        "files_unindexed": len(unindexed),
        "chunks": counts["chunks"],
        "total_tokens": counts["tokens"],
        "index_bytes": store.index_size_bytes(),
        "by_dir": dict(sorted(by_dir.items())),
        "by_file": by_file,
        "unindexed": unindexed,
        "warnings": sorted(warnings),
    }
