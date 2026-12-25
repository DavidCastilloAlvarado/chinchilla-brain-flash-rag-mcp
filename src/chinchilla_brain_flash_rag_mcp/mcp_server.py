"""MCP server definition for chinchilla-brain-flash-rag-mcp."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__
from .config import Config
from .config_docs import configuration_guide
from .errors import FlashRagError
from .freshness import check_freshness_and_refresh
from .index import build, refresh
from .report import build_report, status_info
from .search import search_auto


def _tool_failure(exc: FlashRagError) -> ToolError:
    return ToolError(str(exc))


def create_server(cfg: Config) -> MCPServer:
    server = MCPServer(
        name="chinchilla-brain-flash-rag-mcp",
        version=__version__,
        instructions=(
            "Search local markdown, text, and PDF folders (and optionally image "
            "files when enabled) with hybrid semantic + BM25 retrieval. The index "
            "is built with external HTTPS embeddings and stored locally in LanceDB. "
            "Before helping a user create or edit config.json or connect an MCP "
            "harness, call the config_help tool to retrieve the complete configuration "
            "guide, including required values, provider examples, defaults, the "
            "primary uvx launch form, and a DSH bundle example."
        ),
        log_level="WARNING",
    )

    @server.tool(
        name="search",
        title="Search the knowledge base",
        description=(
            "Search indexed documents. Hybrid (vector + BM25) by default; set "
            "vector_only=true for pure semantic search. The index may be built "
            "or refreshed automatically according to the configuration. "
            "Automatic refreshes run in the background when enabled; results use "
            "the current snapshot. Image results have type='image' and include "
            "the original width and height."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    def search_tool(
        query: Annotated[str, Field(description="Natural-language search query")],
        top_k: Annotated[
            int, Field(ge=1, le=100, description="Maximum number of chunks to return")
        ] = 5,
        path: Annotated[
            str | None,
            Field(description="Optional file or directory prefix, relative to a configured root"),
        ] = None,
        vector_only: Annotated[
            bool, Field(description="Use vector-only search instead of hybrid search")
        ] = False,
    ) -> dict[str, Any]:
        try:
            response, _ = search_auto(
                cfg,
                query,
                top_k,
                path,
                vector_only,
                background=cfg.auto_refresh_background,
            )
            return response
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    @server.tool(
        name="index",
        title="Build the index",
        description=(
            "Build the local index from the configured document directories. "
            "Image files are included when index_images is enabled. "
            "Set rebuild=true to discard an existing index first."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=True,
        ),
    )
    def index_tool(
        rebuild: Annotated[
            bool, Field(description="Discard and rebuild an existing index")
        ] = False,
    ) -> dict[str, Any]:
        try:
            stats = build(cfg, rebuild=rebuild)
            return {
                "stats": stats.as_dict(),
                "model": cfg.model,
                "provider": cfg.provider,
                "data_dir": str(cfg.data_dir),
            }
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    @server.tool(
        name="refresh",
        title="Refresh the index",
        description=(
            "Incrementally update the existing index from the configured directories, "
            "including image files when index_images is enabled."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    def refresh_tool() -> dict[str, Any]:
        try:
            stats = refresh(cfg)
            return {
                "stats": stats.as_dict(),
                "model": cfg.model,
                "provider": cfg.provider,
                "data_dir": str(cfg.data_dir),
            }
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    @server.tool(
        name="status",
        title="Index status",
        description=(
            "Report whether the index is initialized, its model, counts, freshness "
            "metadata and configuration summary. Does not create an index."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def status_tool() -> dict[str, Any]:
        try:
            return status_info(cfg)
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    @server.tool(
        name="report",
        title="Index report",
        description=(
            "Report per-directory and per-file chunk/token statistics and files "
            "that are discovered but not indexed."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def report_tool() -> dict[str, Any]:
        try:
            return build_report(cfg)
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    @server.tool(
        name="check_freshness",
        title="Check and refresh freshness",
        description=(
            "Check whether the index is older than max_age_days and incrementally "
            "refresh it if it is stale."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    def check_freshness_tool(
        max_age_days: Annotated[
            float,
            Field(
                gt=0,
                le=3650,
                description="Refresh when the index is older than this many days",
            ),
        ] = 3.0,
    ) -> dict[str, Any]:
        try:
            return check_freshness_and_refresh(cfg, max_age_days)
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    @server.tool(
        name="config_help",
        title="Configuration help",
        description=(
            "Return the complete configuration guide for helping a user create or "
            "edit config.json or connect an MCP harness: required values, "
            "credentials, provider-specific fields and examples, optional settings "
            "and defaults, image indexing, the primary uvx launch form, and a DSH "
            "bundle example with environment forwarding. Read this before asking "
            "the user for configuration values. The same guide is available without "
            "a config file from the CLI command "
            "`chinchilla-brain-flash-rag-mcp config-docs`."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
        structured_output=False,
    )
    def config_help_tool() -> str:
        try:
            return configuration_guide()
        except FlashRagError as exc:
            raise _tool_failure(exc) from exc

    return server


def serve_stdio(cfg: Config) -> None:
    create_server(cfg).run(transport="stdio")
