"""Command-line entry point for chinchilla-brain-flash-rag-mcp."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, load_config
from .config_docs import configuration_guide, configuration_help, starter_config_text
from .errors import AlreadyInitialized, ConfigError, FlashRagError, NotInitialized
from .freshness import check_freshness_and_refresh
from .index import IndexStats, build, refresh
from .mcp_server import serve_stdio
from .report import build_report, status_info
from .search import search_auto

_DOCUMENTS_README = """# Documents

Put the markdown, text, and PDF files that you want to index here, or point
`directories` in `config.json` at any other folders. Subfolders are included
recursively.

To include images (JPEG, PNG, WebP, GIF, BMP, or TIFF), set
`"index_images": true` in `config.json` and use an embedding endpoint that
accepts image embeddings. Images are reduced and re-encoded as JPEG before
embedding; the source files are not modified.
"""


def _add_config_option(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=argparse.SUPPRESS if suppress else None,
        help=(
            "Path to config.json (default: $CHINCHILLA_BRAIN_FLASH_RAG_MCP_CONFIG or ./config.json)"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chinchilla-brain-flash-rag-mcp",
        description=(
            "Portable MCP server and CLI for hybrid retrieval over local "
            "markdown, text and PDF files (and optionally images) using external "
            "HTTPS embeddings."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    _add_config_option(parser, suppress=False)
    subparsers = parser.add_subparsers(dest="command", title="commands")

    def add_command(
        name: str,
        *,
        aliases: list[str] | None = None,
        help_text: str,
        canonical: str,
    ) -> argparse.ArgumentParser:
        subparser = subparsers.add_parser(
            name,
            aliases=aliases or [],
            help=help_text,
            description=help_text,
        )
        subparser.set_defaults(command=canonical)
        _add_config_option(subparser, suppress=True)
        return subparser

    add_command(
        "serve",
        help_text="Run the MCP server over stdio (the default command)",
        canonical="serve",
    )

    index_parser = add_command(
        "index",
        aliases=["init", "db-init"],
        help_text="Build the index from the configured document directories",
        canonical="index",
    )
    index_parser.add_argument(
        "--rebuild",
        "--force",
        dest="rebuild",
        action="store_true",
        help="Discard an existing index and build it from scratch",
    )
    index_parser.add_argument("--json", action="store_true", help="Print JSON")

    refresh_parser = add_command(
        "refresh",
        aliases=["db-refresh"],
        help_text="Incrementally refresh an initialized index",
        canonical="refresh",
    )
    refresh_parser.add_argument("--json", action="store_true", help="Print JSON")

    search_parser = add_command(
        "search",
        aliases=["query"],
        help_text="Search indexed documents",
        canonical="search",
    )
    search_parser.add_argument("query", help="Natural-language query")
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of chunks to return (default: 5, maximum: 100)",
    )
    search_parser.add_argument(
        "--path",
        default=None,
        help="Optional file or directory prefix, relative to a configured root",
    )
    search_parser.add_argument(
        "--vector-only",
        action="store_true",
        help="Use vector-only search instead of hybrid search",
    )
    search_parser.add_argument("--json", action="store_true", help="Print JSON")

    status_parser = add_command(
        "status",
        aliases=["db-status"],
        help_text="Show index status and configuration summary",
        canonical="status",
    )
    status_parser.add_argument("--json", action="store_true", help="Print JSON")

    report_parser = add_command(
        "report",
        aliases=["db-report"],
        help_text="Show per-directory and per-file statistics",
        canonical="report",
    )
    report_parser.add_argument("--json", action="store_true", help="Print JSON")

    freshness_parser = add_command(
        "check-freshness",
        aliases=["db-fresh", "freshness"],
        help_text="Check the freshness rule and refresh the index if stale",
        canonical="check-freshness",
    )
    freshness_parser.add_argument(
        "--max-age-days",
        type=float,
        default=3.0,
        help="Refresh when the index is older than this many days (default: 3)",
    )
    freshness_parser.add_argument("--json", action="store_true", help="Print JSON")

    docs_parser = add_command(
        "config-docs",
        help_text="Print the complete configuration guide (does not require a config file)",
        canonical="config-docs",
    )
    docs_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the guide as structured JSON instead of Markdown",
    )

    init_parser = add_command(
        "config-init",
        help_text="Create a starter config.json and documents directory",
        canonical="config-init",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing configuration file",
    )

    add_command(
        "config",
        help_text="Print the resolved, secret-free configuration as JSON",
        canonical="config",
    )
    return parser


def _resolve_config_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    environment = os.environ.get("CHINCHILLA_BRAIN_FLASH_RAG_MCP_CONFIG")
    if environment:
        return Path(environment).expanduser()
    return Path("config.json")


def _initialize_config(target: Path, *, force: bool) -> tuple[Path, Path]:
    if target.is_dir():
        raise ConfigError(f"Configuration path is a directory: {target}")
    if target.exists() and not force:
        raise ConfigError(
            f"Configuration already exists: {target}. Use --force to overwrite it."
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(starter_config_text(), encoding="utf-8")
        target.chmod(0o600)
        documents = target.parent / "documents"
        documents.mkdir(parents=True, exist_ok=True)
        readme = documents / "README.md"
        if not readme.exists():
            readme.write_text(_DOCUMENTS_README, encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Could not create the starter configuration: {exc}") from exc
    return target, documents


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _print_stats(stats: IndexStats) -> None:
    print(stats.summary_line())
    for skipped in stats.skipped:
        print(f"skipped: {skipped}", file=sys.stderr)
    for warning in stats.warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _print_index_result(cfg: Config, stats: IndexStats, *, as_json: bool) -> None:
    if as_json:
        _print_json(
            {
                "stats": stats.as_dict(),
                "model": cfg.model,
                "provider": cfg.provider,
                "data_dir": str(cfg.data_dir),
            }
        )
    else:
        _print_stats(stats)


def _print_search_response(response: dict[str, Any]) -> None:
    results = response.get("results") or []
    if not results:
        print(f"No results for: {response.get('query', '')}")
        return
    for result in results:
        print()
        print(f"{result['rank']}. {result['file']}  (score {result['score']:.4f})")
        if result.get("section"):
            print(f"   section: {result['section']}")
        if result.get("page") is not None:
            print(f"   page: {result['page']}")
        if result.get("type") == "image":
            print(f"   image: {result.get('width')}x{result.get('height')}")
        else:
            print(f"   characters: {result['start']}-{result['end']}")
        print()
        for line in str(result.get("text") or "").splitlines():
            print(f"   {line}")


def _print_status(info: dict[str, Any]) -> None:
    print(f"version          {info['version']}")
    print(f"initialized      {'yes' if info['initialized'] else 'no'}")
    model = info.get("model") or "(not indexed)"
    print(f"model            {model}")
    if info.get("model") != info.get("configured_model"):
        print(f"configured model {info.get('configured_model')}")
    print(f"provider         {info.get('provider') or info.get('configured_provider')}")
    print(f"endpoint         {info.get('endpoint')}")
    print(f"dim              {info.get('dim') if info.get('dim') is not None else '?'}")
    print(f"files indexed    {info.get('files_indexed', 0)}")
    print(f"images indexed   {info.get('images_indexed', 0)}")
    print(f"chunks           {info.get('chunks', 0)}")
    print(f"tokens           {info.get('total_tokens', 0)}")
    print(f"created          {info.get('created') or '?'}")
    print(f"updated          {info.get('updated') or '?'}")
    freshness = info.get("freshness")
    if freshness:
        print(
            "freshness        "
            f"last {freshness.get('last_checked') or '?'}, "
            f"stale={'yes' if freshness.get('stale') else 'no'}, "
            f"refreshed={'yes' if freshness.get('refreshed') else 'no'}, "
            f"refreshing={'yes' if freshness.get('refreshing') else 'no'}"
        )
        if freshness.get("last_error"):
            print(f"freshness error  {freshness['last_error']}")
    for directory in info.get("directories", []):
        print(f"directory        {directory['name']}: {directory['path']}")
    print(f"data dir         {info.get('data_dir')}")
    print(f"auto index       {'yes' if info.get('auto_index') else 'no'}")
    print(f"auto refresh bg  {'yes' if info.get('auto_refresh_background') else 'no'}")
    print(f"image indexing   {'yes' if info.get('index_images') else 'no'}")
    if info.get("index_images"):
        print(f"image endpoint   {info.get('image_endpoint')}")
        print(
            "image limits     "
            f"max side {info.get('image_max_dimension')}px, "
            f"JPEG quality {info.get('image_jpeg_quality')}"
        )
    print(
        "chunking         "
        f"max {info.get('chunk_max_tokens')} tokens, "
        f"overlap {info.get('chunk_overlap_tokens')}"
    )


def _print_report(info: dict[str, Any]) -> None:
    print("Knowledge base report")
    print(f"  model      {info.get('model') or '?'}")
    if info.get("dim") is not None:
        print(f"  dimension  {info['dim']}")
    print(
        f"  files      {info.get('files_indexed', 0)} indexed, "
        f"{info.get('files_unindexed', 0)} unindexed"
    )
    print(f"  images     {info.get('images_indexed', 0)} indexed")
    print(f"  chunks     {info.get('chunks', 0)}")
    print(f"  tokens     {info.get('total_tokens', 0)}")
    print(f"  index size {info.get('index_bytes', 0) / (1024.0 * 1024.0):.2f} MB")
    print(f"  created    {info.get('created') or '?'}")
    print(f"  updated    {info.get('updated') or '?'}")
    by_dir = info.get("by_dir") or {}
    if by_dir:
        print()
        print("By directory")
        for directory, stats in by_dir.items():
            print(
                f"  {directory:<32} {stats['files']:>5} files "
                f"{stats.get('images', 0):>4} images "
                f"{stats['chunks']:>6} chunks {stats['tokens']:>10} tokens"
            )
    by_file = info.get("by_file") or []
    if by_file:
        print()
        print("By file")
        for file in by_file:
            kind = "image" if file.get("type") == "image" else "text"
            print(
                f"  {file['file']:<48} {kind:<5} "
                f"{file['chunks']:>6} chunks {file['tokens']:>10} tokens"
            )
    unindexed = info.get("unindexed") or []
    if unindexed:
        print()
        print(f"{len(unindexed)} unindexed file(s):")
        for item in unindexed[:20]:
            print(f"  - {item['file']} ({item['reason']})")
        if len(unindexed) > 20:
            print(f"  ... and {len(unindexed) - 20} more")
    for warning in info.get("warnings") or []:
        print(f"warning: {warning}", file=sys.stderr)


def _print_freshness_result(cfg: Config, result: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        _print_json(result)
        return
    if result.get("refreshed"):
        print("Index was stale; refreshed successfully.")
        stats = result.get("stats")
        if stats:
            _print_stats(IndexStats(**stats))
    else:
        age = result.get("age_days")
        age_text = f"{age:.2f}" if isinstance(age, (int, float)) else "?"
        print(f"Index is fresh (age {age_text} days, limit {result.get('max_age_days')} days).")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "serve"
    try:
        if command == "config-docs":
            if args.json:
                _print_json(configuration_help())
            else:
                print(configuration_guide())
            return 0
        if command == "config-init":
            target = _resolve_config_path(args.config).expanduser()
            config_path, documents = _initialize_config(target, force=args.force)
            print(f"Created configuration: {config_path.resolve()}")
            print(f"Created documents directory: {documents.resolve()}")
            print(
                "Next: edit provider, endpoint, model, and api_key or api_key_env. "
                "If you use api_key_env, set that environment variable before starting "
                "the server."
            )
            print(
                "Run `chinchilla-brain-flash-rag-mcp config-docs` for required values, "
                f"then `chinchilla-brain-flash-rag-mcp --config {config_path.resolve()} "
                "index`."
            )
            return 0
        cfg = load_config(_resolve_config_path(args.config))
        if command == "serve":
            serve_stdio(cfg)
            return 0
        if command == "index":
            stats = build(cfg, rebuild=args.rebuild)
            _print_index_result(cfg, stats, as_json=args.json)
            return 0
        if command == "refresh":
            stats = refresh(cfg)
            _print_index_result(cfg, stats, as_json=args.json)
            return 0
        if command == "search":
            response, outcome = search_auto(
                cfg,
                args.query,
                args.top_k,
                args.path,
                args.vector_only,
            )
            if args.json:
                _print_json(response)
            else:
                if outcome.get("refreshed"):
                    print("index refreshed before search", file=sys.stderr)
                _print_search_response(response)
            return 0
        if command == "status":
            info = status_info(cfg)
            if args.json:
                _print_json(info)
            else:
                _print_status(info)
            return 0
        if command == "report":
            info = build_report(cfg)
            if args.json:
                _print_json(info)
            else:
                _print_report(info)
            return 0
        if command == "check-freshness":
            result = check_freshness_and_refresh(cfg, args.max_age_days)
            _print_freshness_result(cfg, result, as_json=args.json)
            return 0
        if command == "config":
            _print_json(cfg.to_public_dict())
            return 0
        raise FlashRagError(f"Unknown command: {command}")
    except (NotInitialized, AlreadyInitialized) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FlashRagError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
