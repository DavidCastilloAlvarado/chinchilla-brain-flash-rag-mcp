"""Recursive file discovery, ignore rules and content hashing."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from .config import IMAGE_SUFFIXES, SUPPORTED_SUFFIXES, Config, Directory

# Build output, dependency and cache directories that are never indexed.
JUNK_DIR_NAMES = {
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "out",
    "target",
    "vendor",
    "coverage",
    ".next",
    ".nuxt",
    ".cache",
    ".turbo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "tmp",
    "temp",
    "venv",
    ".venv",
}


@dataclass(frozen=True)
class DiscoveredFile:
    key: str
    rel_path: str
    root_name: str
    path: Path
    suffix: str
    size: int


@dataclass
class Discovery:
    files: list[DiscoveredFile] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FileRecord:
    key: str
    rel_path: str
    root_name: str
    path: Path
    suffix: str
    size: int
    mtime: float
    sha256: str


@dataclass
class ScanResult:
    records: list[FileRecord] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_hidden(name: str) -> bool:
    return name.startswith(".")


def discover_directory(directory: Directory, data_dir: Path) -> Discovery:
    """Discover all regular, non-hidden files below one source directory."""
    discovery = Discovery()
    root = directory.path
    data_dir_resolved = data_dir.resolve()
    data_dir_inside = root in data_dir_resolved.parents

    def on_error(error: OSError) -> None:
        discovery.warnings.append(f"Could not inspect path: {error}")

    for current, directories, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=on_error
    ):
        current_path = Path(current)
        directories[:] = sorted(
            name
            for name in directories
            if not _is_hidden(name)
            and name.lower() not in JUNK_DIR_NAMES
            and not (current_path / name).is_symlink()
            and not (data_dir_inside and (current_path / name).resolve() == data_dir_resolved)
        )
        for filename in sorted(filenames):
            if _is_hidden(filename):
                continue
            path = current_path / filename
            if path.is_symlink() or not path.is_file():
                continue
            try:
                stat_result = path.stat()
            except OSError as exc:
                discovery.warnings.append(
                    f"{directory.name}/{path.name}: could not read metadata: {exc}"
                )
                continue
            rel_path = path.relative_to(root).as_posix()
            suffix = f".{path.suffix[1:].lower()}" if path.suffix else ""
            discovery.files.append(
                DiscoveredFile(
                    key=f"{directory.name}/{rel_path}",
                    rel_path=rel_path,
                    root_name=directory.name,
                    path=path,
                    suffix=suffix,
                    size=stat_result.st_size,
                )
            )
    discovery.files.sort(key=lambda item: item.key)
    return discovery


def discover_files(cfg: Config) -> Discovery:
    combined = Discovery()
    for directory in cfg.directories:
        discovery = discover_directory(directory, cfg.data_dir)
        combined.files.extend(discovery.files)
        combined.warnings.extend(discovery.warnings)
    combined.files.sort(key=lambda item: item.key)
    return combined


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scan_files(cfg: Config) -> ScanResult:
    """Scan and hash supported files.

    Empty and oversized files are reported in ``skipped``; permissions and
    other walk errors are reported in ``warnings``.
    """
    discovery = discover_files(cfg)
    result = ScanResult(warnings=list(discovery.warnings))
    for file in discovery.files:
        is_image = file.suffix in IMAGE_SUFFIXES
        if is_image:
            if not cfg.index_images:
                continue
            limit = cfg.image_max_file_bytes
        elif file.suffix in SUPPORTED_SUFFIXES:
            limit = cfg.max_file_bytes
        else:
            continue
        if file.size == 0:
            result.skipped.append(f"{file.key}: empty file")
            continue
        if file.size > limit:
            result.skipped.append(f"{file.key}: {file.size} bytes exceeds {limit} limit")
            continue
        try:
            metadata = file.path.stat()
            digest = sha256_file(file.path)
        except OSError as exc:
            result.skipped.append(f"{file.key}: could not read file for hashing: {exc}")
            continue
        result.records.append(
            FileRecord(
                key=file.key,
                rel_path=file.rel_path,
                root_name=file.root_name,
                path=file.path,
                suffix=file.suffix,
                size=file.size,
                mtime=metadata.st_mtime,
                sha256=digest,
            )
        )
    return result


def scan_for_report(cfg: Config) -> tuple[list[DiscoveredFile], list[str]]:
    """Return every discoverable file and walk warnings for reporting."""
    discovery = discover_files(cfg)
    return discovery.files, discovery.warnings
