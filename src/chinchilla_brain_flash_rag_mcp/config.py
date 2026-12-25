"""Configuration loading and validation.

The package is configured with a JSON file.  Values that describe paths are
resolved relative to the directory containing that file, which makes a
configuration portable between machines.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from . import __version__
from .errors import ConfigError

DEFAULT_CHUNK_MAX_TOKENS = 512
DEFAULT_CHUNK_OVERLAP_TOKENS = 64
DEFAULT_EMBED_BATCH_SIZE = 64
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024
DEFAULT_INDEX_IMAGES = False
DEFAULT_IMAGE_MAX_FILE_BYTES = 20 * 1024 * 1024
DEFAULT_IMAGE_MAX_DIMENSION = 1024
DEFAULT_IMAGE_JPEG_QUALITY = 85
DEFAULT_REQUEST_TIMEOUT_SECS = 120
DEFAULT_MAX_RETRIES = 3
DEFAULT_AUTO_INDEX = False
DEFAULT_AUTO_REFRESH_BACKGROUND = True
DEFAULT_AUTO_REFRESH_MAX_AGE_DAYS = 7.0
DEFAULT_AUTO_REFRESH_CHECK_INTERVAL_HOURS = 24.0
DEFAULT_CHECK_FRESHNESS_DAYS = 3.0
DEFAULT_AZURE_OPENAI_API_VERSION = "2024-10-21"
DEFAULT_AZURE_FOUNDRY_API_VERSION = "2024-05-01-preview"
DEFAULT_VECTOR_INDEX = "flat"
DEFAULT_DATA_DIR = ".chinchilla-brain-flash-rag-mcp"
SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt", ".pdf")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff")
PROVIDERS = ("openai", "openai_compatible", "azure_openai", "azure_foundry", "cohere")

_PROVIDER_ALIASES = {
    "openai": "openai",
    "openai-compatible": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "compatible": "openai_compatible",
    "azure": "azure_openai",
    "azure-openai": "azure_openai",
    "azure_openai": "azure_openai",
    "azure-foundry": "azure_foundry",
    "azure_foundry": "azure_foundry",
    "foundry": "azure_foundry",
    "cohere": "cohere",
    "cohere-v2": "cohere",
    "cohere_v2": "cohere",
    "cohere-foundry": "cohere",
    "cohere_foundry": "cohere",
}

_TOP_LEVEL_KEYS = {
    "model",
    "provider",
    "endpoint",
    "api_key",
    "api_key_env",
    "deployment",
    "api_version",
    "dimensions",
    "directories",
    "directory",
    "data_dir",
    "chunk_max_tokens",
    "chunk_overlap_tokens",
    "embed_batch_size",
    "max_file_bytes",
    "index_images",
    "image_endpoint",
    "image_max_file_bytes",
    "image_max_dimension",
    "image_jpeg_quality",
    "auto_refresh_max_age_days",
    "auto_refresh_check_interval_hours",
    "auto_refresh_background",
    "auto_index",
    "request_timeout_secs",
    "max_retries",
    "vector_index",
}

_SECRET_QUERY_KEYS = {
    "api-key",
    "api_key",
    "apikey",
    "key",
    "token",
    "access_token",
    "authorization",
    "password",
    "secret",
    "sig",
}


@dataclass(frozen=True)
class Directory:
    name: str
    path: Path


@dataclass
class Config:
    config_path: Path
    model: str
    provider: str
    endpoint: str
    api_key: str = field(repr=False)
    api_key_env: str | None = None
    deployment: str | None = None
    api_version: str | None = None
    dimensions: int | None = None
    send_model: bool = True
    directories: list[Directory] = field(default_factory=list)
    data_dir: Path = Path(DEFAULT_DATA_DIR)
    chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    index_images: bool = DEFAULT_INDEX_IMAGES
    image_endpoint: str | None = None
    image_max_file_bytes: int = DEFAULT_IMAGE_MAX_FILE_BYTES
    image_max_dimension: int = DEFAULT_IMAGE_MAX_DIMENSION
    image_jpeg_quality: int = DEFAULT_IMAGE_JPEG_QUALITY
    auto_refresh_max_age_days: float = DEFAULT_AUTO_REFRESH_MAX_AGE_DAYS
    auto_refresh_check_interval_hours: float = DEFAULT_AUTO_REFRESH_CHECK_INTERVAL_HOURS
    auto_refresh_background: bool = DEFAULT_AUTO_REFRESH_BACKGROUND
    auto_index: bool = DEFAULT_AUTO_INDEX
    request_timeout_secs: int = DEFAULT_REQUEST_TIMEOUT_SECS
    max_retries: int = DEFAULT_MAX_RETRIES
    vector_index: str = DEFAULT_VECTOR_INDEX

    @property
    def auth_header_name(self) -> str:
        if self.provider in ("azure_openai", "azure_foundry"):
            return "api-key"
        return "Authorization"

    @property
    def auth_header_value(self) -> str:
        if self.provider in ("azure_openai", "azure_foundry"):
            return self.api_key
        return f"Bearer {self.api_key}"

    @property
    def endpoint_display(self) -> str:
        return sanitize_url(self.endpoint)

    @property
    def image_endpoint_display(self) -> str | None:
        if self.image_endpoint is None:
            return None
        return sanitize_url(self.image_endpoint)

    def to_public_dict(self) -> dict[str, Any]:
        """Return a config representation that is safe to log or display."""
        return {
            "version": __version__,
            "config": str(self.config_path),
            "model": self.model,
            "provider": self.provider,
            "endpoint": self.endpoint_display,
            "deployment": self.deployment,
            "api_version": self.api_version,
            "dimensions": self.dimensions,
            "send_model": self.send_model,
            "api_key": "***",
            "api_key_env": self.api_key_env,
            "directories": [
                {"name": directory.name, "path": str(directory.path)}
                for directory in self.directories
            ],
            "data_dir": str(self.data_dir),
            "chunk_max_tokens": self.chunk_max_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "embed_batch_size": self.embed_batch_size,
            "max_file_bytes": self.max_file_bytes,
            "index_images": self.index_images,
            "image_endpoint": self.image_endpoint_display,
            "image_max_file_bytes": self.image_max_file_bytes,
            "image_max_dimension": self.image_max_dimension,
            "image_jpeg_quality": self.image_jpeg_quality,
            "auto_refresh_max_age_days": self.auto_refresh_max_age_days,
            "auto_refresh_check_interval_hours": self.auto_refresh_check_interval_hours,
            "auto_refresh_background": self.auto_refresh_background,
            "auto_index": self.auto_index,
            "request_timeout_secs": self.request_timeout_secs,
            "max_retries": self.max_retries,
            "vector_index": self.vector_index,
        }


def normalize_provider(raw: str) -> str:
    key = raw.strip().lower()
    provider = _PROVIDER_ALIASES.get(key)
    if provider is None:
        raise ConfigError(f"Unknown provider {raw!r}; expected one of {', '.join(PROVIDERS)}")
    return provider


def infer_provider(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    host = (parts.hostname or "").lower()
    path = parts.path.lower()
    if "/providers/cohere" in path:
        return "cohere"
    if "/openai/deployments/" in path or host.endswith(".openai.azure.com"):
        return "azure_openai"
    if (
        host.endswith(".services.ai.azure.com")
        or host.endswith(".cognitiveservices.azure.com")
        or "/models/embeddings" in path
    ):
        return "azure_foundry"
    if host.endswith("azure.com") and "/openai" in path:
        return "azure_openai"
    if host == "api.openai.com":
        return "openai"
    return "openai_compatible"


def sanitize_url(url: str) -> str:
    """Hide credentials that someone might accidentally put in a URL."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    netloc = parts.netloc
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]
    query = parse_qsl(parts.query, keep_blank_values=True)
    query = [(key, "***" if key.lower() in _SECRET_QUERY_KEYS else value) for key, value in query]
    encoded_query = urlencode(query).replace("%2A", "*")
    return urlunsplit((parts.scheme, netloc, parts.path, encoded_query, ""))


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.lower()
    return host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost")


def _append_path(url: str, segments: list[str]) -> str:
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    new_path = "/" + "/".join(segments)
    return urlunsplit((parts.scheme, parts.netloc, path + new_path, parts.query, ""))


def _ensure_api_version(url: str, api_version: str | None) -> str:
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    if any(key.lower() == "api-version" for key, _ in query):
        return url
    if api_version and api_version.strip():
        query.append(("api-version", api_version.strip()))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def resolve_endpoint(
    provider: str,
    raw: str,
    deployment: str | None,
    api_version: str | None,
) -> tuple[str, bool]:
    """Resolve a provider base URL to its embeddings route.

    Returns ``(resolved_url, send_model)``.  Existing ``/embeddings`` routes
    are never appended twice, and existing query parameters are preserved.
    """
    raw = raw.strip()
    display = sanitize_url(raw)
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise ConfigError(
            f"Invalid embedding endpoint URL {display!r} (expected an https URL)"
        ) from exc
    if parts.scheme not in ("https", "http"):
        raise ConfigError(
            f"Embedding endpoint {display!r} must use https (or http for loopback testing)"
        )
    if parts.scheme == "http" and not _is_loopback_host(parts.hostname):
        raise ConfigError(
            f"Embedding endpoint {display!r} must use https; plain http is only allowed "
            "for loopback hosts"
        )
    if parts.username or parts.password:
        raise ConfigError("Embedding endpoint must not contain credentials; use api_key")
    if not parts.hostname:
        raise ConfigError(f"Embedding endpoint {display!r} has no host")

    path = parts.path.rstrip("/")
    is_embeddings = path.endswith("/embeddings")

    if provider in ("openai", "openai_compatible"):
        if not is_embeddings:
            if path in ("", "/"):
                return _append_path(raw, ["v1", "embeddings"]), True
            return _append_path(raw, ["embeddings"]), True
        return raw, True

    if provider == "azure_openai":
        if is_embeddings:
            if "/openai/deployments/" in path:
                return _ensure_api_version(raw, api_version), False
            return raw, True
        if path.endswith("/openai/v1") or path.endswith("/v1"):
            return _append_path(raw, ["embeddings"]), True
        if "/openai/deployments/" in path:
            return _ensure_api_version(_append_path(raw, ["embeddings"]), api_version), False
        if deployment is None or not deployment.strip() or "/" in deployment:
            raise ConfigError(
                "Azure OpenAI requires a deployment name; set 'deployment' or 'model'"
            )
        # Accept both the service root and the conventional .../openai base.
        if path.endswith("/openai"):
            path_base = _append_path(raw, ["deployments", deployment.strip(), "embeddings"])
        else:
            path_base = _append_path(
                raw, ["openai", "deployments", deployment.strip(), "embeddings"]
            )
        return _ensure_api_version(path_base, api_version), False

    if provider == "azure_foundry":
        if not is_embeddings:
            if path.endswith("/openai/v1") or path.endswith("/v1"):
                raw = _append_path(raw, ["embeddings"])
            elif path.endswith("/models"):
                raw = _append_path(raw, ["embeddings"])
            else:
                raw = _append_path(raw, ["models", "embeddings"])
        final_path = urlsplit(raw).path.rstrip("/")
        if "/openai/v1/" in final_path or final_path.endswith("/v1/embeddings"):
            return raw, True
        return _ensure_api_version(raw, api_version), True

    if provider == "cohere":
        # Cohere v2 uses one route for text and images.  Foundry exposes that
        # route below /providers/cohere/v2/embed; the hosted Cohere API uses
        # /v2/embed directly.
        if path.endswith("/providers/cohere/v2/embed") or path.endswith("/v2/embed"):
            return raw, True
        if path.endswith("/providers/cohere/v2"):
            return _append_path(raw, ["embed"]), True
        if path.endswith("/providers/cohere"):
            return _append_path(raw, ["v2", "embed"]), True
        if path.endswith("/v2"):
            return _append_path(raw, ["embed"]), True
        if path in ("", "/"):
            if (parts.hostname or "").lower().endswith(".services.ai.azure.com"):
                return _append_path(raw, ["providers", "cohere", "v2", "embed"]), True
            return _append_path(raw, ["v2", "embed"]), True
        # A custom path prefix (for example a gateway) is preserved.
        return _append_path(raw, ["v2", "embed"]), True

    raise ConfigError(f"Unsupported provider {provider!r}")


def _validate_endpoint(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http"):
        raise ConfigError("Embedding endpoint must use https (or loopback http)")
    if parts.scheme == "http" and not _is_loopback_host(parts.hostname):
        raise ConfigError("Plain http endpoints are only allowed on loopback hosts")
    if parts.username or parts.password:
        raise ConfigError("Embedding endpoint must not contain credentials; use api_key")
    if not parts.hostname:
        raise ConfigError("Embedding endpoint has no host")


def resolve_image_endpoint(
    provider: str,
    endpoint: str,
    explicit: str | None,
    index_images: bool,
) -> str | None:
    """Resolve the optional image-embedding route.

    Azure Foundry's model-inference image route mirrors the text route:
    ``/models/images/embeddings``.  Cohere v2 accepts text and images on the
    same route, so an image endpoint is derived from the text endpoint.
    Other providers can opt in by setting ``image_endpoint`` explicitly.
    """
    if explicit is not None:
        explicit = explicit.strip()
        _validate_endpoint(explicit)
    if not index_images:
        return explicit
    if explicit is not None:
        return explicit
    if provider == "cohere":
        return endpoint
    if provider == "azure_foundry":
        parts = urlsplit(endpoint)
        path = parts.path.rstrip("/")
        suffix = "/models/embeddings"
        if path.endswith(suffix):
            image_path = path[: -len(suffix)] + "/models/images/embeddings"
            return urlunsplit((parts.scheme, parts.netloc, image_path, parts.query, ""))
        raise ConfigError(
            "Image indexing with provider 'azure_foundry' requires the "
            "'/models/embeddings' route; set 'image_endpoint' explicitly for "
            "OpenAI-compatible /v1 endpoints"
        )
    raise ConfigError(
        "Enable 'index_images' only with provider 'azure_foundry' or 'cohere', "
        "or set 'image_endpoint' to an image-embedding route"
    )


def _derive_directory_name(path: Path) -> str:
    raw = path.name or "root"
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-_.")
    return name or "root"


def _validate_directory_name(name: str) -> str:
    if name != name.strip() or not name:
        raise ConfigError("Directory names must be non-empty and have no outer whitespace")
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ConfigError(f"Invalid directory name {name!r}")
    if any(ord(character) < 32 for character in name):
        raise ConfigError(f"Invalid directory name {name!r}")
    return name


def _parse_directories(data: dict[str, Any], base_dir: Path) -> list[Directory]:
    raw_directories = data.get("directories")
    if raw_directories is None and "directory" in data:
        raw_directories = [data["directory"]]
    if raw_directories is None:
        raise ConfigError("Configuration must set 'directories' (a folder or list of folders)")
    if isinstance(raw_directories, (str, dict)):
        raw_directories = [raw_directories]
    if not isinstance(raw_directories, list) or not raw_directories:
        raise ConfigError("'directories' must be a non-empty list")

    directories: list[Directory] = []
    names: set[str] = set()
    for item in raw_directories:
        explicit_name: str | None = None
        if isinstance(item, str):
            raw_path = item
        elif isinstance(item, dict):
            if "path" not in item or not isinstance(item["path"], str):
                raise ConfigError("Each directory object must have a string 'path'")
            raw_path = item["path"]
            explicit_name = item.get("name")
            if explicit_name is not None and not isinstance(explicit_name, str):
                raise ConfigError("Directory 'name' must be a string")
        else:
            raise ConfigError("Directory entries must be strings or objects with 'path'")
        if not raw_path.strip():
            raise ConfigError("Directory paths must be non-empty")

        path = Path(os.path.expanduser(raw_path))
        if not path.is_absolute():
            path = base_dir / path
        path = path.resolve()
        if not path.is_dir():
            raise ConfigError(f"Directory does not exist: {path}")

        if explicit_name is not None:
            name = _validate_directory_name(explicit_name)
            if name in names:
                raise ConfigError(f"Duplicate directory name {name!r}")
        else:
            base_name = _derive_directory_name(path)
            name = base_name
            suffix = 2
            while name in names:
                name = f"{base_name}-{suffix}"
                suffix += 1
        names.add(name)
        directories.append(Directory(name=name, path=path))

    for index, first in enumerate(directories):
        for second in directories[index + 1 :]:
            if first.path == second.path:
                raise ConfigError(f"Duplicate source directory: {first.path}")
            if first.path in second.path.parents or second.path in first.path.parents:
                raise ConfigError(
                    f"Source directories must not be nested: {first.path} and {second.path}"
                )
    return directories


def _get_string(data: dict[str, Any], key: str) -> str | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{key}' must be a non-empty string")
    return value.strip()


def _get_positive_int(
    data: dict[str, Any], key: str, default: int, *, upper: int | None = None
) -> int:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{key}' must be a positive integer")
    if upper is not None and value > upper:
        raise ConfigError(f"'{key}' must be at most {upper}")
    return value


def _get_nonnegative_int(data: dict[str, Any], key: str, default: int) -> int:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"'{key}' must be a non-negative integer")
    return value


def _get_float(
    data: dict[str, Any],
    key: str,
    default: float,
    *,
    allow_zero: bool = False,
) -> float:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{key}' must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"'{key}' must be a finite number")
    if value < 0 or (not allow_zero and value == 0):
        qualifier = "non-negative" if allow_zero else "greater than zero"
        raise ConfigError(f"'{key}' must be {qualifier}")
    return value


def _get_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' must be true or false")
    return value


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def parse_config(data: dict[str, Any], config_path: Path) -> Config:
    if not isinstance(data, dict):
        raise ConfigError("Configuration must be a JSON object")
    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"Unknown configuration key(s): {', '.join(unknown)}")

    base_dir = config_path.parent
    model = _get_string(data, "model")
    if model is None:
        raise ConfigError("Configuration must set 'model'")

    raw_endpoint = _get_string(data, "endpoint")
    raw_provider = _get_string(data, "provider")
    if raw_provider is None or raw_provider.lower() == "auto":
        if raw_endpoint is None:
            provider = "openai"
        else:
            _validate_endpoint(raw_endpoint)
            provider = infer_provider(raw_endpoint)
    else:
        provider = normalize_provider(raw_provider)

    if raw_endpoint is None:
        if provider != "openai":
            raise ConfigError("Configuration must set 'endpoint' for this provider")
        raw_endpoint = "https://api.openai.com/v1"
    _validate_endpoint(raw_endpoint)

    if provider == "azure_openai":
        deployment = _get_string(data, "deployment") or model
        api_version = _get_string(data, "api_version") or DEFAULT_AZURE_OPENAI_API_VERSION
    elif provider == "azure_foundry":
        deployment = _get_string(data, "deployment")
        api_version = _get_string(data, "api_version") or DEFAULT_AZURE_FOUNDRY_API_VERSION
    else:
        deployment = _get_string(data, "deployment")
        api_version = _get_string(data, "api_version")

    endpoint, send_model = resolve_endpoint(provider, raw_endpoint, deployment, api_version)
    _validate_endpoint(endpoint)

    api_key = _get_string(data, "api_key")
    api_key_env = _get_string(data, "api_key_env")
    if api_key is not None and api_key_env is not None:
        raise ConfigError("Set only one of 'api_key' or 'api_key_env'")
    if api_key is None and api_key_env is None:
        raise ConfigError("Configuration must set 'api_key' or 'api_key_env'")
    if api_key_env is not None:
        env_value = os.environ.get(api_key_env)
        if not env_value:
            raise ConfigError(f"Environment variable {api_key_env!r} is not set or empty")
        api_key = env_value.strip()
    if not api_key:
        raise ConfigError("The embedding API key is empty")

    directories = _parse_directories(data, base_dir)
    raw_data_dir = data.get("data_dir", DEFAULT_DATA_DIR)
    if not isinstance(raw_data_dir, str) or not raw_data_dir.strip():
        raise ConfigError("'data_dir' must be a non-empty string")
    data_dir = Path(os.path.expanduser(raw_data_dir))
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir
    data_dir = data_dir.resolve()
    if data_dir.exists() and not data_dir.is_dir():
        raise ConfigError(f"'data_dir' exists but is not a directory: {data_dir}")
    for directory in directories:
        if _is_within(data_dir, directory.path):
            raise ConfigError(f"'data_dir' must not be inside source directory {directory.path}")

    chunk_max_tokens = _get_positive_int(
        data, "chunk_max_tokens", DEFAULT_CHUNK_MAX_TOKENS, upper=100_000
    )
    chunk_overlap_tokens = _get_nonnegative_int(
        data, "chunk_overlap_tokens", DEFAULT_CHUNK_OVERLAP_TOKENS
    )
    if chunk_overlap_tokens >= chunk_max_tokens:
        raise ConfigError("'chunk_overlap_tokens' must be smaller than 'chunk_max_tokens'")
    embed_batch_size = _get_positive_int(
        data, "embed_batch_size", DEFAULT_EMBED_BATCH_SIZE, upper=2048
    )
    max_file_bytes = _get_positive_int(
        data, "max_file_bytes", DEFAULT_MAX_FILE_BYTES, upper=1024 * 1024 * 1024
    )
    index_images = _get_bool(data, "index_images", DEFAULT_INDEX_IMAGES)
    image_endpoint_raw = _get_string(data, "image_endpoint")
    image_max_file_bytes = _get_positive_int(
        data, "image_max_file_bytes", DEFAULT_IMAGE_MAX_FILE_BYTES, upper=100 * 1024 * 1024
    )
    image_max_dimension = _get_positive_int(
        data, "image_max_dimension", DEFAULT_IMAGE_MAX_DIMENSION, upper=4096
    )
    if image_max_dimension < 128:
        raise ConfigError("'image_max_dimension' must be at least 128")
    image_jpeg_quality = _get_positive_int(
        data, "image_jpeg_quality", DEFAULT_IMAGE_JPEG_QUALITY, upper=95
    )
    image_endpoint = resolve_image_endpoint(provider, endpoint, image_endpoint_raw, index_images)
    auto_refresh_max_age_days = _get_float(
        data, "auto_refresh_max_age_days", DEFAULT_AUTO_REFRESH_MAX_AGE_DAYS
    )
    auto_refresh_check_interval_hours = _get_float(
        data,
        "auto_refresh_check_interval_hours",
        DEFAULT_AUTO_REFRESH_CHECK_INTERVAL_HOURS,
        allow_zero=True,
    )
    auto_refresh_background = _get_bool(
        data, "auto_refresh_background", DEFAULT_AUTO_REFRESH_BACKGROUND
    )
    auto_index = _get_bool(data, "auto_index", DEFAULT_AUTO_INDEX)
    request_timeout_secs = _get_positive_int(
        data, "request_timeout_secs", DEFAULT_REQUEST_TIMEOUT_SECS, upper=3600
    )
    max_retries = _get_nonnegative_int(data, "max_retries", DEFAULT_MAX_RETRIES)
    if max_retries > 20:
        raise ConfigError("'max_retries' must be at most 20")

    dimensions = _get_positive_int(data, "dimensions", 0, upper=1_000_000)
    if "dimensions" in data and data["dimensions"] is None:
        dimensions = 0
    dimensions_value = dimensions or None

    vector_index = data.get("vector_index") or DEFAULT_VECTOR_INDEX
    if not isinstance(vector_index, str):
        raise ConfigError("'vector_index' must be 'flat', 'ivf_pq', or 'hnsw_sq'")
    vector_index = vector_index.strip().lower()
    if vector_index not in {"flat", "ivf_pq", "hnsw_sq"}:
        raise ConfigError("'vector_index' must be 'flat', 'ivf_pq', or 'hnsw_sq'")

    return Config(
        config_path=config_path,
        model=model,
        provider=provider,
        endpoint=endpoint,
        api_key=api_key,
        api_key_env=api_key_env,
        deployment=deployment,
        api_version=api_version,
        dimensions=dimensions_value,
        send_model=send_model,
        directories=directories,
        data_dir=data_dir,
        chunk_max_tokens=chunk_max_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        embed_batch_size=embed_batch_size,
        max_file_bytes=max_file_bytes,
        index_images=index_images,
        image_endpoint=image_endpoint,
        image_max_file_bytes=image_max_file_bytes,
        image_max_dimension=image_max_dimension,
        image_jpeg_quality=image_jpeg_quality,
        auto_refresh_max_age_days=auto_refresh_max_age_days,
        auto_refresh_check_interval_hours=auto_refresh_check_interval_hours,
        auto_refresh_background=auto_refresh_background,
        auto_index=auto_index,
        request_timeout_secs=request_timeout_secs,
        max_retries=max_retries,
        vector_index=vector_index,
    )


def load_config(path: str | Path = "config.json") -> Config:
    config_path = Path(path).expanduser().resolve()
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Configuration file not found: {config_path}. "
            "Run `chinchilla-brain-flash-rag-mcp config-init --config "
            f"{config_path}` to create a starter file, or pass --config. "
            "Run `chinchilla-brain-flash-rag-mcp config-docs` for required values."
        ) from exc
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file {config_path}: {exc}") from exc
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Configuration file {config_path} is not valid JSON: {exc}") from exc
    return parse_config(parsed, config_path)
