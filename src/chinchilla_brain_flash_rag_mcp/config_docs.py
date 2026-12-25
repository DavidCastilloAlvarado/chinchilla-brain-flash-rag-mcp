"""Configuration documentation shared by the CLI and the MCP server."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

from .config import (
    DEFAULT_AUTO_INDEX,
    DEFAULT_AUTO_REFRESH_BACKGROUND,
    DEFAULT_AUTO_REFRESH_CHECK_INTERVAL_HOURS,
    DEFAULT_AUTO_REFRESH_MAX_AGE_DAYS,
    DEFAULT_AZURE_FOUNDRY_API_VERSION,
    DEFAULT_AZURE_OPENAI_API_VERSION,
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_DATA_DIR,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_IMAGE_JPEG_QUALITY,
    DEFAULT_IMAGE_MAX_DIMENSION,
    DEFAULT_IMAGE_MAX_FILE_BYTES,
    DEFAULT_INDEX_IMAGES,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT_SECS,
    DEFAULT_VECTOR_INDEX,
)
from .errors import ConfigError

_PACKAGE = "chinchilla_brain_flash_rag_mcp"
_STARTER_CONFIG_RESOURCE = "config.example.json"


def starter_config_text() -> str:
    """Return the packaged starter configuration exactly as shipped."""

    try:
        return (
            resources.files(_PACKAGE)
            .joinpath(_STARTER_CONFIG_RESOURCE)
            .read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError("The packaged starter configuration could not be read") from exc


def starter_config() -> dict[str, Any]:
    """Return the packaged starter configuration as a JSON object."""

    try:
        parsed = json.loads(starter_config_text())
    except json.JSONDecodeError as exc:
        raise ConfigError("The packaged starter configuration is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ConfigError("The packaged starter configuration must be a JSON object")
    return parsed


def _required_fields() -> list[dict[str, Any]]:
    return [
        {
            "name": "directories",
            "keys": ["directories"],
            "type": "string, object, or non-empty array",
            "description": (
                "One or more existing folders to index recursively. Each entry is a path "
                "string or an object with 'path' and optional 'name'. Relative paths are "
                "resolved against the directory containing config.json. Source folders "
                "must not be duplicated or nested, and data_dir must not be inside a "
                "source folder. The legacy 'directory' key can replace a single-root "
                "'directories'."
            ),
            "example": ["./documents"],
        },
        {
            "name": "model",
            "keys": ["model"],
            "type": "string",
            "description": (
                "The embedding model name understood by the provider. For azure_openai "
                "this is also the default deployment name when 'deployment' is omitted."
            ),
            "example": "text-embedding-3-small",
        },
        {
            "name": "api credential",
            "keys": ["api_key", "api_key_env"],
            "one_of": True,
            "type": "string",
            "description": (
                "Set exactly one. Prefer api_key_env, which names an environment variable "
                "that must be present and non-empty in the MCP server process. api_key "
                "stores the secret directly in config.json."
            ),
            "example": {"api_key_env": "OPENAI_API_KEY"},
        },
    ]


def _credential_notes() -> list[str]:
    return [
        (
            "Set exactly one of api_key and api_key_env; setting both is an error. "
            "api_key_env is recommended because the secret stays out of config.json."
        ),
        (
            "The environment variable named by api_key_env must be set before the "
            "server starts and must be inherited by the MCP server process. DSH "
            "scrubs ambient environment variables for stdio servers, so pass the "
            "variable explicitly in the server row."
        ),
        (
            "Endpoint URLs must not contain credentials; userinfo in endpoint URLs "
            "is rejected. Use api_key or api_key_env instead."
        ),
        (
            "Do not commit config.json when it contains api_key. Prefer an environment "
            "variable or the harness's credential store."
        ),
        (
            "The CLI 'config' command and the MCP tools redact the API key; it is "
            "shown as '***'."
        ),
    ]


def _provider_selection() -> dict[str, Any]:
    return {
        "guidance": (
            "Set provider and endpoint explicitly. If provider is omitted (or is "
            "'auto'), it is inferred from endpoint; if both provider and endpoint are "
            "omitted, provider defaults to openai and endpoint defaults to "
            "https://api.openai.com/v1. Every provider other than openai requires "
            "endpoint."
        ),
        "canonical_providers": [
            "openai",
            "openai_compatible",
            "azure_openai",
            "azure_foundry",
            "cohere",
        ],
        "accepted_aliases": (
            "openai-compatible/compatible for openai_compatible; azure or azure-openai "
            "for azure_openai; azure-foundry or foundry for azure_foundry; and "
            "cohere-v2/cohere_v2/cohere-foundry for cohere. 'auto' means infer."
        ),
        "endpoint_forms": (
            "Use the provider base URL or a complete /embeddings URL. HTTPS is "
            "required. Plain HTTP is accepted only for loopback hosts for local "
            "testing. Existing query parameters are preserved, and Azure routes add "
            "api-version when needed."
        ),
    }


def _providers() -> list[dict[str, Any]]:
    return [
        {
            "provider": "openai",
            "summary": (
                "Hosted OpenAI API. endpoint is optional because this provider has a "
                "default; model is required."
            ),
            "endpoint_example": "https://api.openai.com/v1",
            "endpoint_required": False,
            "auth": "Authorization: Bearer <api_key>",
            "route_notes": (
                "A base URL resolves to /v1/embeddings; a complete /embeddings URL "
                "is used as-is."
            ),
            "image_notes": (
                "Images are opt-in and require an explicit image_endpoint containing "
                "an image-capable embedding route."
            ),
            "example": {
                "directories": ["./documents"],
                "provider": "openai",
                "endpoint": "https://api.openai.com/v1",
                "model": "text-embedding-3-small",
                "api_key_env": "OPENAI_API_KEY",
            },
        },
        {
            "provider": "openai_compatible",
            "summary": (
                "Any service that implements the OpenAI embeddings request format. "
                "Set endpoint, model, and the credential explicitly."
            ),
            "endpoint_example": "https://embeddings.example.com/v1",
            "endpoint_required": True,
            "auth": "Authorization: Bearer <api_key>",
            "route_notes": (
                "A base URL resolves to /embeddings; a complete /embeddings URL is "
                "used as-is."
            ),
            "image_notes": (
                "Images are opt-in and require an explicit image_endpoint containing "
                "an image-capable embedding route."
            ),
            "example": {
                "directories": ["./documents"],
                "provider": "openai_compatible",
                "endpoint": "https://embeddings.example.com/v1",
                "model": "my-embedding-model",
                "api_key_env": "EMBEDDING_API_KEY",
            },
        },
        {
            "provider": "azure_openai",
            "summary": (
                "Azure OpenAI embeddings deployment. endpoint is the resource URL; "
                "model is the deployment name unless deployment is set explicitly."
            ),
            "endpoint_example": "https://<resource>.openai.azure.com",
            "endpoint_required": True,
            "auth": "api-key: <api_key>",
            "route_notes": (
                "The route resolves to /openai/deployments/<deployment>/embeddings "
                "with api-version (default "
                f"{DEFAULT_AZURE_OPENAI_API_VERSION})."
            ),
            "image_notes": (
                "Images are opt-in and require an explicit image_endpoint. "
                "openai_compatible-style /v1 routes are also accepted for Azure "
                "OpenAI."
            ),
            "example": {
                "directories": ["./documents"],
                "provider": "azure_openai",
                "endpoint": "https://<resource>.openai.azure.com",
                "model": "my-embedding-deployment",
                "api_key_env": "AZURE_OPENAI_API_KEY",
            },
        },
        {
            "provider": "azure_foundry",
            "summary": (
                "Azure AI Foundry model-inference embeddings route. Set endpoint, "
                "model, and the credential explicitly."
            ),
            "endpoint_example": "https://<resource>.services.ai.azure.com",
            "endpoint_required": True,
            "auth": "api-key: <api_key>",
            "route_notes": (
                "The base URL resolves to /models/embeddings with api-version "
                f"(default {DEFAULT_AZURE_FOUNDRY_API_VERSION}). An /openai/v1 route "
                "is also accepted for OpenAI-compatible deployments."
            ),
            "image_notes": (
                "When the text route ends in /models/embeddings, the image route "
                "defaults to /models/images/embeddings with the same API version; "
                "otherwise set image_endpoint explicitly."
            ),
            "example": {
                "directories": ["./documents"],
                "provider": "azure_foundry",
                "endpoint": "https://<resource>.services.ai.azure.com",
                "model": "text-embedding-3-small",
                "api_key_env": "AZURE_FOUNDRY_API_KEY",
            },
        },
        {
            "provider": "cohere",
            "summary": (
                "Cohere v2 embeddings, including Cohere models deployed through "
                "Azure AI Foundry. The hosted API and Foundry use different routes, "
                "which are derived from endpoint."
            ),
            "endpoint_example": "https://<resource>.services.ai.azure.com",
            "endpoint_required": True,
            "auth": "Authorization: Bearer <api_key>",
            "route_notes": (
                "A Foundry base URL resolves to /providers/cohere/v2/embed; "
                "https://api.cohere.com resolves to /v2/embed. Existing "
                "/v2/embed or /providers/cohere/v2/embed routes are used as-is."
            ),
            "image_notes": (
                "Text and images share the same Cohere v2 route, so no separate "
                "image_endpoint is needed."
            ),
            "example": {
                "directories": ["./documents"],
                "provider": "cohere",
                "endpoint": "https://<resource>.services.ai.azure.com",
                "model": "Cohere-Embed-V5-Fast",
                "api_key_env": "AZURE_FOUNDRY_API_KEY",
            },
        },
    ]


def _optional_fields() -> list[dict[str, Any]]:
    return [
        {
            "name": "data_dir",
            "default": DEFAULT_DATA_DIR,
            "description": (
                "Local index, manifest, and metadata directory. Relative paths resolve "
                "next to config.json. It must not be inside a source directory."
            ),
        },
        {
            "name": "directory",
            "default": None,
            "description": (
                "Legacy alias for a single-root 'directories'. Use 'directories' for "
                "new configuration."
            ),
        },
        {
            "name": "provider",
            "default": None,
            "description": (
                "Embedding provider. Inferred from endpoint when omitted; defaults "
                "to openai when endpoint is omitted too."
            ),
        },
        {
            "name": "endpoint",
            "default": None,
            "description": (
                "Provider base URL or complete embeddings URL. Defaults to "
                "https://api.openai.com/v1 only when provider is openai; required "
                "for all other providers."
            ),
        },
        {
            "name": "deployment",
            "default": None,
            "description": (
                "Azure OpenAI deployment name. Defaults to model for azure_openai; "
                "not needed for other providers."
            ),
        },
        {
            "name": "api_version",
            "default": "provider default",
            "description": (
                f"Azure API version (azure_openai default {DEFAULT_AZURE_OPENAI_API_VERSION}; "
                f"azure_foundry default {DEFAULT_AZURE_FOUNDRY_API_VERSION}). Not used "
                "by Cohere v2."
            ),
        },
        {
            "name": "dimensions",
            "default": None,
            "description": (
                "Requested embedding dimensions where supported. Omit (or set null) "
                "to use the model default. Changing it requires a matching index or "
                "a rebuild."
            ),
        },
        {
            "name": "chunk_max_tokens",
            "default": DEFAULT_CHUNK_MAX_TOKENS,
            "description": "Maximum chunk size in cl100k_base tokens (at most 100000).",
        },
        {
            "name": "chunk_overlap_tokens",
            "default": DEFAULT_CHUNK_OVERLAP_TOKENS,
            "description": "Chunk overlap in tokens; must be smaller than chunk_max_tokens.",
        },
        {
            "name": "embed_batch_size",
            "default": DEFAULT_EMBED_BATCH_SIZE,
            "description": "Texts sent per embedding request (1-2048).",
        },
        {
            "name": "max_file_bytes",
            "default": DEFAULT_MAX_FILE_BYTES,
            "description": "Skip text and PDF files larger than this many bytes.",
        },
        {
            "name": "index_images",
            "default": DEFAULT_INDEX_IMAGES,
            "description": (
                "Include supported image files. Requires provider cohere, "
                "azure_foundry with a /models/embeddings route, or an explicit "
                "image_endpoint."
            ),
        },
        {
            "name": "image_endpoint",
            "default": None,
            "description": (
                "Complete image-embedding URL. Derived for cohere and for "
                "azure_foundry with a /models/embeddings route; set explicitly for "
                "other image-capable providers."
            ),
        },
        {
            "name": "image_max_file_bytes",
            "default": DEFAULT_IMAGE_MAX_FILE_BYTES,
            "description": "Skip image files larger than this many bytes.",
        },
        {
            "name": "image_max_dimension",
            "default": DEFAULT_IMAGE_MAX_DIMENSION,
            "description": (
                "Maximum width/height of the JPEG sent for embedding (128-4096). "
                "Source files are not modified."
            ),
        },
        {
            "name": "image_jpeg_quality",
            "default": DEFAULT_IMAGE_JPEG_QUALITY,
            "description": "JPEG quality used when re-encoding reduced images (1-95).",
        },
        {
            "name": "auto_index",
            "default": DEFAULT_AUTO_INDEX,
            "description": (
                "When true, a search before the first index builds it synchronously. "
                "When false, search reports that the index is not initialized."
            ),
        },
        {
            "name": "auto_refresh_background",
            "default": DEFAULT_AUTO_REFRESH_BACKGROUND,
            "description": (
                "Run automatic pre-search refresh in a background worker in the MCP "
                "server and search the current snapshot immediately. CLI searches "
                "stay synchronous."
            ),
        },
        {
            "name": "auto_refresh_max_age_days",
            "default": DEFAULT_AUTO_REFRESH_MAX_AGE_DAYS,
            "description": (
                "During a pre-search freshness check, refresh an index older than "
                "this many days."
            ),
        },
        {
            "name": "auto_refresh_check_interval_hours",
            "default": DEFAULT_AUTO_REFRESH_CHECK_INTERVAL_HOURS,
            "description": (
                "Minimum interval between automatic pre-search freshness checks. "
                "Use 0 to check on every search."
            ),
        },
        {
            "name": "request_timeout_secs",
            "default": DEFAULT_REQUEST_TIMEOUT_SECS,
            "description": "Per-request HTTP timeout (1-3600 seconds).",
        },
        {
            "name": "max_retries",
            "default": DEFAULT_MAX_RETRIES,
            "description": "Retries for retryable HTTP statuses and network errors (0-20).",
        },
        {
            "name": "vector_index",
            "default": DEFAULT_VECTOR_INDEX,
            "description": (
                "flat (exact), ivf_pq, or hnsw_sq. Approximate indexes are created "
                "once the table has at least 256 chunks."
            ),
        },
    ]


def _image_indexing() -> dict[str, Any]:
    return {
        "enabled_by": "index_images: true",
        "provider_requirements": [
            (
                "cohere: text and images use the same derived Cohere v2 route; no "
                "separate image_endpoint is needed."
            ),
            (
                "azure_foundry: the text route must end in /models/embeddings; the "
                "image route then defaults to /models/images/embeddings with the "
                "same API version."
            ),
            (
                "openai, openai_compatible, and azure_openai: set image_endpoint "
                "explicitly to an image-capable embeddings route."
            ),
        ],
        "notes": [
            (
                "Supported image suffixes: .jpg, .jpeg, .png, .webp, .gif, .bmp, "
                ".tif, and .tiff. Animated GIFs and multi-page TIFFs use the first "
                "frame."
            ),
            (
                "Each image is oriented, converted to RGB, reduced to at most "
                "image_max_dimension on its longest side, and re-encoded as JPEG. "
                "The original file is never modified."
            ),
            (
                "Images count against image_max_file_bytes, while text/PDF files "
                "count against max_file_bytes. PDFs remain text-only."
            ),
            (
                "Image search results have type='image' and include the original "
                "orientation-aware width and height."
            ),
        ],
    }


def _behavior() -> dict[str, Any]:
    return {
        "notes": [
            (
                "config.json is read at process startup. Restart the MCP server or "
                "CLI process after editing it."
            ),
            (
                "The index records the model and vector dimensions and rejects a "
                "later mismatch. Rebuild after changing model, dimensions, or "
                "chunking settings if needed."
            ),
            (
                "auto_index=false (default): search errors until index is built. "
                "auto_index=true: the first search builds the index synchronously."
            ),
            (
                "With auto_refresh_background=true (default), an MCP search that "
                "finds a stale index starts one refresh worker and searches the "
                "current snapshot immediately. The status tool reports progress "
                "and errors. Explicit refresh, check_freshness, CLI searches, and "
                "the initial auto_index build remain synchronous."
            ),
        ],
    }


def _harness() -> dict[str, Any]:
    return {
        "guidance": [
            (
                "Run the server over stdio. The 'serve' command is optional because "
                "stdio serving is the default."
            ),
            (
                "Pass --config with an absolute path. Paths inside config.json are "
                "resolved relative to the config file, not the process working "
                "directory."
            ),
            (
                "The primary launch command is `uvx chinchilla-brain-flash-rag-mcp "
                "--config /absolute/path/to/config.json serve`. If `uvx` is not on "
                "the harness PATH, use the absolute path to `uvx` or the absolute "
                "installed `chinchilla-brain-flash-rag-mcp` executable as a fallback. "
                "Do not print anything to stdout while serving; diagnostics belong "
                "on stderr."
            ),
            (
                "If api_key_env is used, the harness must explicitly provide that "
                "environment variable to the MCP process. Do not assume ambient shell "
                "variables are inherited."
            ),
        ],
        "mcp_json_example": {
            "mcpServers": {
                "chinchilla-brain-flash-rag-mcp": {
                    "command": "uvx",
                    "args": [
                        "chinchilla-brain-flash-rag-mcp",
                        "--config",
                        "/absolute/path/to/config.json",
                        "serve",
                    ],
                    "env": {
                        "OPENAI_API_KEY": "<from your harness secret store>"
                    },
                }
            }
        },
        "dsh": (
            "DeepSeek Harness (DSH): connect this as a stdio server through a "
            "configuration-only bundle using @deepseek-ai/dsh-mcp-client, or through "
            "the experimental Connectors tab. The primary form uses the same `uvx` "
            "command as the generic example. If the DSH host PATH does not include "
            "`uvx`, substitute the absolute path to `uvx` or the absolute installed "
            "executable in `command`. Pass `--config` with an absolute path. DSH "
            "scrubs ambient credentials; explicitly pass the variable named by "
            "api_key_env in the server row (for example, with a Cordis !!js "
            "process.env.EXAMPLE expression) or use a wrapper that provides it. The "
            "variable in env must match api_key_env exactly. Example bundle patch:"
        ),
        "dsh_yaml_example": (
            "- insert:\n"
            "    - id: mcp-chinchilla-brain-flash-rag-mcp\n"
            "      name: '@deepseek-ai/dsh-mcp-client'\n"
            "      config:\n"
            "        serverName: chinchilla-brain-flash-rag-mcp\n"
            "        transport: stdio\n"
            "        command: uvx\n"
            "        args: ['chinchilla-brain-flash-rag-mcp', '--config', "
            "'/absolute/path/to/config.json', 'serve']\n"
            "        env:\n"
            "          OPENAI_API_KEY: !!js process.env.OPENAI_API_KEY"
        ),
    }


def _commands() -> dict[str, str]:
    return {
        "config_init": (
            "chinchilla-brain-flash-rag-mcp config-init [--config PATH] [--force]"
        ),
        "config_docs": "chinchilla-brain-flash-rag-mcp config-docs [--json]",
        "status": "chinchilla-brain-flash-rag-mcp --config PATH status --json",
        "resolved_config": "chinchilla-brain-flash-rag-mcp --config PATH config",
        "index": "chinchilla-brain-flash-rag-mcp --config PATH index",
        "search": (
            'chinchilla-brain-flash-rag-mcp --config PATH search "your query"'
        ),
        "serve": "chinchilla-brain-flash-rag-mcp --config PATH serve",
    }


def configuration_help() -> dict[str, Any]:
    """Return the complete configuration guide as structured data."""

    return {
        "title": "chinchilla-brain-flash-rag-mcp configuration guide",
        "config_path": {
            "precedence": [
                "--config PATH",
                "$CHINCHILLA_BRAIN_FLASH_RAG_MCP_CONFIG",
                "./config.json",
            ],
            "relative_paths": (
                "Paths inside config.json are resolved against the directory "
                "containing the config file, not the process working directory."
            ),
            "starter": (
                "Run `chinchilla-brain-flash-rag-mcp config-init --config <path>` "
                "to write the packaged starter configuration and create a "
                "documents/ directory."
            ),
        },
        "required": _required_fields(),
        "credentials": _credential_notes(),
        "provider_selection": _provider_selection(),
        "providers": _providers(),
        "optional": _optional_fields(),
        "image_indexing": _image_indexing(),
        "behavior": _behavior(),
        "harness": _harness(),
        "commands": _commands(),
        "starter_config": starter_config(),
    }


def _format_default(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    return f"`{value}`"


def _json_lines(value: Any) -> list[str]:
    return ["```json", json.dumps(value, ensure_ascii=False, indent=2), "```"]


def configuration_guide() -> str:
    """Return the complete configuration guide as Markdown."""

    data = configuration_help()
    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    add(f"# {data['title']}")
    add()
    add(
        "This guide is available from the MCP tool `config_help` and from the CLI "
        "command `chinchilla-brain-flash-rag-mcp config-docs`. It documents every "
        "supported configuration key and the values required for each provider."
    )
    add()
    add(
        "To inspect the values currently in effect, call the MCP `status` tool or "
        "run the CLI `config` command; the API key is redacted."
    )
    add()
    add("## Configuration file")
    add()
    add(
        "The server reads a JSON configuration file at startup. The lookup order is:"
    )
    add()
    for source in data["config_path"]["precedence"]:
        add(f"- `{source}`")
    add()
    add(data["config_path"]["relative_paths"])
    add()
    add(data["config_path"]["starter"])
    add()
    add("## Required values")
    add()
    add("| Field | Type | What to provide |")
    add("| --- | --- | --- |")
    for field in data["required"]:
        keys = " / ".join(f"`{key}`" for key in field["keys"])
        add(f"| {keys} | {field['type']} | {field['description']} |")
    add()
    add("### Credentials and security")
    add()
    for note in data["credentials"]:
        add(f"- {note}")
    add()
    add("## Provider and endpoint")
    add()
    add(data["provider_selection"]["guidance"])
    add()
    add(f"Canonical providers: {', '.join(f'`{p}`' for p in data['provider_selection']['canonical_providers'])}.")
    add()
    add(f"Accepted aliases: {data['provider_selection']['accepted_aliases']}")
    add()
    add(data["provider_selection"]["endpoint_forms"])
    add()
    add(
        "The starter configuration uses `text-embedding-3-small` with "
        "`dimensions` set to 1536. When you switch provider or model, set "
        "`dimensions` to a size supported by the new model, or remove it to use "
        "the model default. An existing index must match the configured "
        "dimensions or be rebuilt."
    )
    add()
    for provider in data["providers"]:
        add(f"### {provider['provider']}")
        add()
        add(provider["summary"])
        add()
        add(f"- Endpoint example: `{provider['endpoint_example']}`")
        add(f"- Endpoint required: {'yes' if provider['endpoint_required'] else 'no'}")
        add(f"- Auth: {provider['auth']}")
        add(f"- Route: {provider['route_notes']}")
        add(f"- Images: {provider['image_notes']}")
        add()
        lines.extend(_json_lines(provider["example"]))
        add()
    add("## Optional settings")
    add()
    add("| Key | Default | Description |")
    add("| --- | --- | --- |")
    for field in data["optional"]:
        add(
            f"| `{field['name']}` | {_format_default(field['default'])} | "
            f"{field['description']} |"
        )
    add()
    add("## Image indexing")
    add()
    add(f"Enable with `{data['image_indexing']['enabled_by']}`.")
    add()
    for note in data["image_indexing"]["provider_requirements"]:
        add(f"- {note}")
    add()
    for note in data["image_indexing"]["notes"]:
        add(f"- {note}")
    add()
    add("## Index behavior")
    add()
    for note in data["behavior"]["notes"]:
        add(f"- {note}")
    add()
    add("## Connecting a harness")
    add()
    for note in data["harness"]["guidance"]:
        add(f"- {note}")
    add()
    lines.extend(_json_lines(data["harness"]["mcp_json_example"]))
    add()
    add(data["harness"]["dsh"])
    add()
    add("```yaml")
    add(data["harness"]["dsh_yaml_example"])
    add("```")
    add()
    add("## Useful commands")
    add()
    for label, command in data["commands"].items():
        add(f"- `{label}`: `{command}`")
    add()
    add("## Starter configuration")
    add()
    add("This is the file written by `config-init`:")
    add()
    lines.extend(_json_lines(data["starter_config"]))
    add()

    return "\n".join(lines)
