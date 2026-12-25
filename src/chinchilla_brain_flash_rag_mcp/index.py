"""Build and incrementally refresh the LanceDB index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .chunker import Chunk, chunk_file, chunk_text
from .config import IMAGE_SUFFIXES, Config
from .embedder import IMAGE_REQUEST_MAX_BYTES, EmbeddingClient
from .errors import AlreadyInitialized, ConfigError, FlashRagError, ImageError, NotInitialized
from .images import prepare_image
from .locking import IndexWriteLock
from .pdf import extract_pdf_pages
from .scanner import FileRecord, scan_files
from .store import SCHEMA_VERSION, Store
from .utils import now_rfc3339


@dataclass
class IndexStats:
    files_added: int = 0
    files_updated: int = 0
    files_removed: int = 0
    files_unchanged: int = 0
    chunks_added: int = 0
    chunks_removed: int = 0
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "files_added": self.files_added,
            "files_updated": self.files_updated,
            "files_removed": self.files_removed,
            "files_unchanged": self.files_unchanged,
            "chunks_added": self.chunks_added,
            "chunks_removed": self.chunks_removed,
            "skipped": list(self.skipped),
            "warnings": list(self.warnings),
        }

    def summary_line(self) -> str:
        return (
            f"+{self.files_added} new, ~{self.files_updated} updated, "
            f"-{self.files_removed} removed, {self.files_unchanged} unchanged "
            f"({self.chunks_added} chunks added, {self.chunks_removed} removed)"
        )


@dataclass
class DraftChunk:
    section: str
    page: int | None
    start: int
    end: int
    text: str
    tokens: int
    embed_text: str
    modality: str = "text"
    image_data_url: str | None = None
    image_width: int | None = None
    image_height: int | None = None


@dataclass
class PreparedDraft:
    key: str
    sha256: str
    mtime: float
    size: int
    chunks: list[DraftChunk]


def validate_index_model(cfg: Config, store: Store) -> None:
    meta = store.load_meta()
    if "model" not in meta and "dimensions" not in meta:
        return
    stored_model = meta.get("model")
    if stored_model is not None and stored_model != cfg.model:
        raise ConfigError(
            f"The index was built with model {stored_model!r}, but the configuration "
            f"now uses {cfg.model!r}. Rebuild the index with --rebuild."
        )
    if cfg.dimensions is not None:
        actual_dimension = meta.get("dim")
        if store.exists():
            actual_dimension = store.vector_dimension()
        if actual_dimension is not None and actual_dimension != cfg.dimensions:
            raise ConfigError(
                f"The index uses {actual_dimension} dimensions, but the configuration "
                f"now requests {cfg.dimensions}. Rebuild the index with --rebuild."
            )


def build(cfg: Config, rebuild: bool = False) -> IndexStats:
    with IndexWriteLock(cfg.data_dir):
        return _build(cfg, rebuild)


def _build(cfg: Config, rebuild: bool) -> IndexStats:
    store = Store(cfg.data_dir)
    if store.initialized():
        if not rebuild:
            raise AlreadyInitialized(
                "The index already exists. Use refresh for incremental updates or "
                "pass rebuild=true to discard and rebuild it."
            )
        store.clear()
    elif rebuild:
        store.clear()
    elif store.exists() and not store.load_manifest():
        # A partial build with no committed file entry cannot be trusted.
        store.drop_table()
        meta = store.load_meta()
        meta.pop("dim", None)
        store.save_meta(meta)

    validate_index_model(cfg, store)

    store.ensure_schema()
    meta = store.load_meta()
    meta.setdefault("created", now_rfc3339())
    meta.update(
        {
            "model": cfg.model,
            "provider": cfg.provider,
            "dimensions": cfg.dimensions,
            "directories": [
                {"name": directory.name, "path": str(directory.path)}
                for directory in cfg.directories
            ],
            "schema_version": SCHEMA_VERSION,
            "initialized": False,
        }
    )
    store.save_meta(meta)

    stats = _sync_files(cfg, store)
    _finalize(cfg, store, mark_initialized=True)
    return stats


def refresh(cfg: Config) -> IndexStats:
    with IndexWriteLock(cfg.data_dir):
        return _refresh(cfg)


def _refresh(cfg: Config) -> IndexStats:
    store = Store(cfg.data_dir)
    if not store.initialized():
        raise NotInitialized(
            "The index has not been built yet. Run 'chinchilla-brain-flash-rag-mcp index' first."
        )
    validate_index_model(cfg, store)
    store.ensure_schema()
    stats = _sync_files(cfg, store)
    _finalize(cfg, store, mark_initialized=True)
    return stats


def _prepare_file(cfg: Config, record: FileRecord) -> tuple[PreparedDraft | None, list[str]]:
    if record.suffix == ".pdf":
        extraction = extract_pdf_pages(record.path)
        if not extraction.pages:
            reasons = [f"{record.key}: {reason}" for reason in extraction.skipped] or [
                f"{record.key}: no chunkable content"
            ]
            return None, reasons
        drafts: list[DraftChunk] = []
        for page in extraction.pages:
            for chunk in chunk_text(
                page.text,
                "",
                cfg.chunk_max_tokens,
                cfg.chunk_overlap_tokens,
            ):
                drafts.append(
                    _draft_from_chunk(
                        chunk,
                        page=page.page,
                        embed_text=f"{record.key} (page {page.page})\n{chunk.text}",
                    )
                )
        if not drafts:
            return None, [f"{record.key}: no chunkable content"]
        return (
            PreparedDraft(
                key=record.key,
                sha256=record.sha256,
                mtime=record.mtime,
                size=record.size,
                chunks=drafts,
            ),
            [],
        )

    if record.suffix in IMAGE_SUFFIXES:
        if not cfg.index_images:
            return None, [f"{record.key}: image indexing is disabled"]
        try:
            prepared = prepare_image(record.path, cfg)
        except ImageError as exc:
            return None, [f"{record.key}: {exc}"]
        label = f"Image: {record.key}"
        draft = DraftChunk(
            section="",
            page=None,
            start=0,
            end=0,
            text=label,
            tokens=0,
            embed_text=label,
            modality="image",
            image_data_url=prepared.data_url,
            image_width=prepared.source_width,
            image_height=prepared.source_height,
        )
        return (
            PreparedDraft(
                key=record.key,
                sha256=record.sha256,
                mtime=record.mtime,
                size=record.size,
                chunks=[draft],
            ),
            [],
        )

    try:
        with record.path.open("r", encoding="utf-8", newline="") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        return None, [f"{record.key}: could not decode as UTF-8 or read file: {exc}"]

    drafts: list[DraftChunk] = []
    for chunk in chunk_file(text, record.key, cfg.chunk_max_tokens, cfg.chunk_overlap_tokens):
        embed_text = (
            chunk.text if not chunk.section else f"{record.key} > {chunk.section}\n{chunk.text}"
        )
        drafts.append(_draft_from_chunk(chunk, page=None, embed_text=embed_text))
    if not drafts:
        return None, [f"{record.key}: no chunkable content"]
    return (
        PreparedDraft(
            key=record.key,
            sha256=record.sha256,
            mtime=record.mtime,
            size=record.size,
            chunks=drafts,
        ),
        [],
    )


def _draft_from_chunk(chunk: Chunk, *, page: int | None, embed_text: str) -> DraftChunk:
    return DraftChunk(
        section=chunk.section,
        page=page,
        start=chunk.start,
        end=chunk.end,
        text=chunk.text,
        tokens=chunk.tokens,
        embed_text=embed_text,
    )


def _sync_files(cfg: Config, store: Store) -> IndexStats:
    scan = scan_files(cfg)
    old = store.load_manifest()
    stats = IndexStats(skipped=list(scan.skipped), warnings=list(scan.warnings))
    current_keys = {record.key for record in scan.records}

    removed_keys = [key for key in old if key not in current_keys]
    for key in removed_keys:
        entry = old.get(key) or {}
        stats.files_removed += 1
        stats.chunks_removed += int(entry.get("chunks") or 0)
        store.delete_file(key)
        old.pop(key, None)
    if removed_keys:
        store.save_manifest(old)

    to_process: list[FileRecord] = []
    for record in scan.records:
        entry = old.get(record.key)
        if entry is not None and entry.get("sha256") == record.sha256:
            stats.files_unchanged += 1
        elif entry is not None:
            stats.files_updated += 1
            stats.chunks_removed += int(entry.get("chunks") or 0)
            to_process.append(record)
        else:
            stats.files_added += 1
            to_process.append(record)

    embedder: EmbeddingClient | None = None
    group: list[PreparedDraft] = []
    group_chunks = 0
    group_image_bytes = 0
    try:
        for record in to_process:
            draft, reasons = _prepare_file(cfg, record)
            if draft is None:
                stats.skipped.extend(reasons)
                if record.key in old:
                    stats.files_updated = max(0, stats.files_updated - 1)
                else:
                    stats.files_added = max(0, stats.files_added - 1)
                if record.key in old:
                    store.delete_file(record.key)
                    old.pop(record.key, None)
                    store.save_manifest(old)
                continue

            chunk_count = len(draft.chunks)
            draft_image_bytes = sum(
                len(chunk.image_data_url)
                for chunk in draft.chunks
                if chunk.image_data_url is not None
            )
            if group and (
                group_chunks + chunk_count > cfg.embed_batch_size
                or (
                    group_image_bytes > 0
                    and draft_image_bytes > 0
                    and group_image_bytes + draft_image_bytes > IMAGE_REQUEST_MAX_BYTES
                )
            ):
                if embedder is None:
                    embedder = EmbeddingClient(cfg)
                _flush_group(cfg, store, embedder, group, stats, old)
                group = []
                group_chunks = 0
                group_image_bytes = 0
            group.append(draft)
            group_chunks += chunk_count
            group_image_bytes += draft_image_bytes
            if group_chunks >= cfg.embed_batch_size:
                if embedder is None:
                    embedder = EmbeddingClient(cfg)
                _flush_group(cfg, store, embedder, group, stats, old)
                group = []
                group_chunks = 0
                group_image_bytes = 0
        if group:
            if embedder is None:
                embedder = EmbeddingClient(cfg)
            _flush_group(cfg, store, embedder, group, stats, old)
    finally:
        if embedder is not None:
            embedder.close()
    return stats


def _flush_group(
    cfg: Config,
    store: Store,
    embedder: EmbeddingClient,
    group: list[PreparedDraft],
    stats: IndexStats,
    manifest: dict[str, Any],
) -> None:
    if not group:
        return
    chunks = [chunk for draft in group for chunk in draft.chunks]
    vectors: list[list[float] | None] = [None] * len(chunks)
    text_positions = [index for index, chunk in enumerate(chunks) if chunk.modality == "text"]
    image_positions = [index for index, chunk in enumerate(chunks) if chunk.modality == "image"]
    if text_positions:
        text_vectors = embedder.embed_all([chunks[index].embed_text for index in text_positions])
        if len(text_vectors) != len(text_positions):
            raise FlashRagError(
                f"Embedding provider returned {len(text_vectors)} text vectors for "
                f"{len(text_positions)} chunks"
            )
        for position, vector in zip(text_positions, text_vectors, strict=True):
            vectors[position] = vector
    if image_positions:
        data_urls: list[str] = []
        for index in image_positions:
            data_url = chunks[index].image_data_url
            if data_url is None:
                raise FlashRagError("Internal error: image chunk has no prepared payload")
            data_urls.append(data_url)
        image_vectors = embedder.embed_images(data_urls)
        if len(image_vectors) != len(image_positions):
            raise FlashRagError(
                f"Embedding provider returned {len(image_vectors)} image vectors for "
                f"{len(image_positions)} images"
            )
        for position, vector in zip(image_positions, image_vectors, strict=True):
            vectors[position] = vector
    if any(vector is None for vector in vectors):
        raise FlashRagError("Embedding provider did not return a vector for every chunk")
    complete_vectors = [vector for vector in vectors if vector is not None]
    if len(complete_vectors) != len(chunks):
        raise FlashRagError("Embedding provider did not return a vector for every chunk")
    expected_dimension = len(complete_vectors[0])
    if expected_dimension == 0:
        raise FlashRagError("Embedding provider returned an empty vector")
    for vector in complete_vectors:
        if len(vector) != expected_dimension:
            raise FlashRagError(
                "Embedding provider returned inconsistent dimensions "
                f"({len(vector)} vs {expected_dimension})"
            )
    if cfg.dimensions is not None and expected_dimension != cfg.dimensions:
        raise FlashRagError(
            f"Embedding provider returned {expected_dimension} dimensions but "
            f"'dimensions' requested {cfg.dimensions}"
        )

    meta = store.load_meta()
    stored_dimension = meta.get("dim")
    if stored_dimension not in (None, 0, expected_dimension):
        raise FlashRagError(
            f"The index contains {stored_dimension}-dimensional vectors but the "
            f"provider returned {expected_dimension} dimensions. Rebuild the index "
            "after checking the model configuration."
        )
    meta["dim"] = expected_dimension
    store.save_meta(meta)

    vector_iter = iter(complete_vectors)
    rows_by_file: list[tuple[PreparedDraft, list[dict[str, Any]]]] = []
    for draft in group:
        rows: list[dict[str, Any]] = []
        for chunk_number, chunk in enumerate(draft.chunks):
            vector = next(vector_iter)
            rows.append(
                {
                    "id": f"{draft.key}#{chunk_number}",
                    "file_path": draft.key,
                    "section": chunk.section,
                    "page": chunk.page if chunk.page is not None else -1,
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                    "tokens": chunk.tokens,
                    "file_hash": draft.sha256,
                    "mtime": draft.mtime,
                    "modality": chunk.modality,
                    "image_width": chunk.image_width,
                    "image_height": chunk.image_height,
                    "vector": vector,
                }
            )
        rows_by_file.append((draft, rows))

    for draft, rows in rows_by_file:
        store.upsert_file(draft.key, rows, expected_dimension)
        modality = draft.chunks[0].modality
        manifest_entry: dict[str, Any] = {
            "sha256": draft.sha256,
            "mtime": draft.mtime,
            "size": draft.size,
            "chunks": len(rows),
            "type": modality,
        }
        if modality == "image":
            manifest_entry["width"] = draft.chunks[0].image_width
            manifest_entry["height"] = draft.chunks[0].image_height
        manifest[draft.key] = manifest_entry
        store.save_manifest(manifest)
        stats.chunks_added += len(rows)


def _finalize(cfg: Config, store: Store, *, mark_initialized: bool) -> None:
    meta = store.load_meta()
    dimension = meta.get("dim") or cfg.dimensions
    if not store.exists():
        if dimension is None:
            with EmbeddingClient(cfg) as embedder:
                dimension = len(
                    embedder.embed_one("chinchilla-brain-flash-rag-mcp dimension probe")
                )
        store.create_table(int(dimension))
    elif dimension is None:
        dimension = store.vector_dimension()

    if cfg.dimensions is not None and int(dimension) != cfg.dimensions:
        raise FlashRagError(
            f"Index dimension {dimension} does not match configured dimensions {cfg.dimensions}"
        )
    if store.vector_dimension() != int(dimension):
        raise FlashRagError(
            f"Stored vectors have dimension {store.vector_dimension()}, expected {dimension}"
        )

    store.ensure_fts_index()
    store.ensure_vector_index(cfg.vector_index)

    meta = store.load_meta()
    meta.update(
        {
            "updated": now_rfc3339(),
            "dim": int(dimension),
            "model": cfg.model,
            "provider": cfg.provider,
            "dimensions": cfg.dimensions,
            "directories": [
                {"name": directory.name, "path": str(directory.path)}
                for directory in cfg.directories
            ],
            "schema_version": SCHEMA_VERSION,
            "index_images": cfg.index_images,
            "initialized": mark_initialized,
        }
    )
    meta.setdefault("created", now_rfc3339())
    store.save_meta(meta)
