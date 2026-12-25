"""LanceDB storage for chunks, metadata and the incremental manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa
from lancedb.index import FTS, HnswSq, IvfPq

from .errors import NotInitialized, StoreError
from .utils import atomic_write_json, read_json_file

TABLE_NAME = "chunks"
LANCE_DIR_NAME = "lancedb"
META_FILE = "meta.json"
MANIFEST_FILE = "manifest.json"
FRESHNESS_FILE = "freshness.json"
SCHEMA_VERSION = 2
VECTOR_INDEX_MIN_ROWS = 256


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def make_schema(dimensions: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("file_path", pa.string()),
            pa.field("section", pa.string()),
            pa.field("page", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("start", pa.int64()),
            pa.field("end", pa.int64()),
            pa.field("tokens", pa.int32()),
            pa.field("file_hash", pa.string()),
            pa.field("mtime", pa.float64()),
            pa.field("modality", pa.string()),
            pa.field("image_width", pa.int32()),
            pa.field("image_height", pa.int32()),
            pa.field("vector", pa.list_(pa.float32(), dimensions)),
        ]
    )


class Store:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.lance_dir = self.data_dir / LANCE_DIR_NAME
        self.meta_path = self.data_dir / META_FILE
        self.manifest_path = self.data_dir / MANIFEST_FILE
        self.freshness_path = self.data_dir / FRESHNESS_FILE
        self._db: lancedb.db.DBConnection | None = None
        self._table: lancedb.table.LanceTable | None = None

    @property
    def db(self) -> lancedb.db.DBConnection:
        if self._db is None:
            self.lance_dir.mkdir(parents=True, exist_ok=True)
            self._db = lancedb.connect(self.lance_dir)
        return self._db

    @property
    def table(self) -> lancedb.table.LanceTable:
        if self._table is None:
            try:
                self._table = self.db.open_table(TABLE_NAME)
            except Exception as exc:  # noqa: BLE001 - LanceDB raises several types
                raise NotInitialized(
                    "The index has not been built yet. Run 'chinchilla-brain-flash-rag-mcp index' "
                    "or the MCP 'index' tool first."
                ) from exc
        return self._table

    def exists(self) -> bool:
        if not self.lance_dir.is_dir():
            return False
        try:
            tables = self.db.list_tables()
            names = getattr(tables, "tables", tables)
            return TABLE_NAME in list(names)
        except Exception:  # noqa: BLE001 - corrupt/absent store means "not initialized"
            return False

    def load_meta(self) -> dict[str, Any]:
        data = read_json_file(self.meta_path, {})
        return data if isinstance(data, dict) else {}

    def save_meta(self, meta: dict[str, Any]) -> None:
        atomic_write_json(self.meta_path, meta)

    def update_meta(self, **values: Any) -> dict[str, Any]:
        meta = self.load_meta()
        meta.update(values)
        self.save_meta(meta)
        return meta

    def load_manifest(self) -> dict[str, Any]:
        data = read_json_file(self.manifest_path, {})
        if not isinstance(data, dict):
            return {}
        return {
            key: value
            for key, value in data.items()
            if isinstance(key, str) and isinstance(value, dict)
        }

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        atomic_write_json(self.manifest_path, manifest)

    def initialized(self) -> bool:
        return self.exists() and bool(self.load_meta().get("initialized"))

    def create_table(self, dimensions: int) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._table = self.db.create_table(TABLE_NAME, data=[], schema=make_schema(dimensions))

    def drop_table(self) -> None:
        if self.exists():
            self.db.drop_table(TABLE_NAME)
        self._table = None

    def clear(self) -> None:
        self.drop_table()
        for path in (self.meta_path, self.manifest_path, self.freshness_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def ensure_schema(self) -> None:
        """Add columns introduced after the index was first created."""
        if not self.exists():
            return
        existing = set(self.table.schema.names)
        missing: list[pa.Field] = []
        if "modality" not in existing:
            missing.append(pa.field("modality", pa.string(), nullable=True))
        if "image_width" not in existing:
            missing.append(pa.field("image_width", pa.int32(), nullable=True))
        if "image_height" not in existing:
            missing.append(pa.field("image_height", pa.int32(), nullable=True))
        if not missing:
            return
        try:
            self.table.add_columns(missing)
        except Exception as exc:  # noqa: BLE001 - translate LanceDB failures
            raise StoreError(f"Could not migrate the LanceDB table schema: {exc}") from exc
        self._table = None
        self.update_meta(schema_version=SCHEMA_VERSION)

    def add_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        try:
            self.table.add(rows)
        except Exception as exc:  # noqa: BLE001 - translate LanceDB failures
            raise StoreError(f"Could not add chunks to the LanceDB table: {exc}") from exc

    def delete_file(self, file_key: str) -> None:
        if not self.exists():
            return
        try:
            self.table.delete(f"file_path = {_sql_string(file_key)}")
        except Exception as exc:  # noqa: BLE001 - translate LanceDB failures
            raise StoreError(f"Could not remove old chunks for {file_key!r}: {exc}") from exc

    def upsert_file(self, file_key: str, rows: list[dict[str, Any]], dimensions: int) -> None:
        if not self.exists():
            self.create_table(dimensions)
        else:
            self.ensure_schema()
            self.delete_file(file_key)
        if rows:
            self.add_rows(rows)

    def count_rows(self) -> int:
        return int(self.table.count_rows())

    def vector_dimension(self) -> int:
        try:
            field = self.table.schema.field("vector")
            return int(field.type.list_size)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Could not read the vector dimension from the index: {exc}") from exc

    def ensure_fts_index(self) -> None:
        if not self.exists() or self.count_rows() == 0:
            return
        try:
            indices = self.table.list_indices()
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Could not inspect LanceDB indices: {exc}") from exc
        if any(
            getattr(index, "index_type", "") == "FTS" and "text" in getattr(index, "columns", [])
            for index in indices
        ):
            return
        try:
            self.table.create_index("text", config=FTS(remove_stop_words=True))
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Could not create the full-text search index: {exc}") from exc

    def ensure_vector_index(self, vector_index: str) -> None:
        if vector_index == "flat" or not self.exists():
            return
        row_count = self.count_rows()
        if row_count < VECTOR_INDEX_MIN_ROWS:
            return
        try:
            indices = self.table.list_indices()
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Could not inspect LanceDB indices: {exc}") from exc
        if any("vector" in getattr(index, "columns", []) for index in indices):
            return
        config = (
            IvfPq(distance_type="cosine")
            if vector_index == "ivf_pq"
            else HnswSq(distance_type="cosine")
        )
        try:
            self.table.create_index("vector", config=config)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Could not create the vector index: {exc}") from exc

    def file_stats(self) -> list[dict[str, Any]]:
        """Return per-file chunk, token, and modality statistics."""
        columns = ["file_path", "tokens"]
        names = set(self.table.schema.names)
        if "modality" in names:
            columns.append("modality")
        try:
            table = self.table.to_lance().to_table(columns=columns)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"Could not read per-file statistics: {exc}") from exc
        totals: dict[str, dict[str, Any]] = {}
        for row in table.to_pylist():
            file_key = row["file_path"]
            entry = totals.setdefault(
                file_key,
                {
                    "chunks": 0,
                    "tokens": 0,
                    "type": row.get("modality") or "text",
                },
            )
            entry["chunks"] += 1
            entry["tokens"] += int(row.get("tokens") or 0)
        return [
            {
                "file": file_key,
                "type": entry["type"],
                "chunks": entry["chunks"],
                "tokens": entry["tokens"],
            }
            for file_key, entry in sorted(totals.items())
        ]

    def counts(self) -> dict[str, int]:
        file_stats = self.file_stats()
        images = sum(1 for item in file_stats if item.get("type") == "image")
        return {
            "files": len(file_stats),
            "images": images,
            "chunks": sum(item["chunks"] for item in file_stats),
            "tokens": sum(item["tokens"] for item in file_stats),
        }

    def index_size_bytes(self) -> int:
        total = 0
        paths = [self.meta_path, self.manifest_path, self.freshness_path]
        if self.lance_dir.is_dir():
            paths.extend(path for path in self.lance_dir.rglob("*") if path.is_file())
        for path in paths:
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def search(
        self,
        vector: list[float],
        limit: int,
        *,
        text_query: str | None = None,
        path_prefix: str | None = None,
        vector_only: bool = False,
    ) -> list[dict[str, Any]]:
        table = self.table
        if vector_only:
            query = table.search(vector, query_type="vector").metric("cosine")
            columns = ["file_path", "section", "page", "start", "end", "text", "_distance"]
            names = set(table.schema.names)
            for optional in ("modality", "image_width", "image_height"):
                if optional in names:
                    columns.append(optional)
            query = query.select(columns)
        else:
            query = (
                table.search(None, query_type="hybrid")
                .vector(vector)
                .text(text_query or "")
                .metric("cosine")
            )
        if path_prefix:
            query = query.where(f"starts_with(file_path, {_sql_string(path_prefix)})")
        return query.limit(limit).to_list()
