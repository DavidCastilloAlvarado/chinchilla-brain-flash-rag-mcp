"""Structure-aware chunking for markdown and plain text."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import tiktoken


@dataclass
class Chunk:
    index: int
    text: str
    section: str
    start: int
    end: int
    tokens: int


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode_ordinary(text))


def _split_long(text: str, max_tokens: int, overlap_tokens: int) -> list[tuple[str, int]]:
    encoding = _encoding()
    tokens = encoding.encode_ordinary(text)
    if len(tokens) <= max_tokens:
        return [(text, 0)]
    decoded, offsets = encoding.decode_with_offsets(tokens)
    parts: list[tuple[str, int]] = []
    start = 0
    total = len(tokens)
    first = True
    while start < total:
        size = max_tokens if first else max(1, max_tokens - overlap_tokens)
        end = min(start + size, total)
        char_start = offsets[start] if start < len(offsets) else len(decoded)
        char_end = offsets[end] if end < len(offsets) else len(decoded)
        part = decoded[char_start:char_end]
        if part:
            parts.append((part, char_start))
        if end >= total:
            break
        start = end
        first = False
    return parts or [(text, 0)]


def _pack(
    units: list[tuple[str, int]],
    source: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, int]]:
    if not units:
        return []
    chunks: list[tuple[str, int, int]] = []
    encoding = _encoding()
    total_units = len(units)
    index = 0
    chunk_start = units[0][1]

    while index < total_units:
        unit, unit_offset = units[index]
        unit_end = unit_offset + len(unit)
        if chunk_start > unit_offset:
            chunk_start = unit_offset
        if count_tokens(source[chunk_start:unit_end]) > max_tokens:
            chunk_start = unit_offset

        last = index
        while last + 1 < total_units:
            next_unit, next_offset = units[last + 1]
            next_end = next_offset + len(next_unit)
            if count_tokens(source[chunk_start:next_end]) > max_tokens:
                break
            last += 1

        last_unit, last_offset = units[last]
        chunk_end = last_offset + len(last_unit)
        text = source[chunk_start:chunk_end]
        chunks.append((text, chunk_start, chunk_end))
        if last + 1 >= total_units:
            break

        next_index = last + 1
        next_start = units[next_index][1]
        if overlap_tokens > 0:
            tokens = encoding.encode_ordinary(text)
            if len(tokens) > 1:
                overlap = min(overlap_tokens, len(tokens) - 1)
                _, offsets = encoding.decode_with_offsets(tokens)
                token_index = len(tokens) - overlap
                if token_index < len(offsets):
                    candidate = chunk_start + offsets[token_index]
                    if chunk_start <= candidate < chunk_end:
                        next_start = candidate

        if next_start > units[next_index][1]:
            next_start = units[next_index][1]
        index = next_index
        chunk_start = next_start
    return chunks


def _paragraph_units(text: str, max_tokens: int, overlap_tokens: int) -> list[tuple[str, int]]:
    units: list[tuple[str, int]] = []
    cursor = 0
    for paragraph in text.split("\n\n"):
        if not paragraph.strip():
            continue
        found = text.find(paragraph, cursor)
        if found < 0:
            found = cursor
        cursor = found + len(paragraph)
        stripped = paragraph.strip()
        leading = len(paragraph) - len(paragraph.lstrip())
        offset = found + leading
        for part, relative in _split_long(stripped, max_tokens, overlap_tokens):
            units.append((part, offset + relative))
    return units


def _units_to_chunks(
    units: list[tuple[str, int]],
    section: str,
    source: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    packed = _pack(units, source, max_tokens, overlap_tokens)
    chunks: list[Chunk] = []
    for index, (text, start, end) in enumerate(packed):
        chunks.append(
            Chunk(
                index=index,
                text=text,
                section=section,
                start=start,
                end=end,
                tokens=count_tokens(text),
            )
        )
    return chunks


@dataclass
class _RawSection:
    breadcrumb: str
    body: str
    base_offset: int


def _lines_with_offsets(text: str) -> list[tuple[str, int]]:
    lines: list[tuple[str, int]] = []
    offset = 0
    for piece in text.splitlines(keepends=True):
        line = piece
        if line.endswith("\n"):
            line = line[:-1]
        if line.endswith("\r"):
            line = line[:-1]
        lines.append((line, offset))
        offset += len(piece)
    return lines


def _is_fence(line: str) -> bool:
    trimmed = line.lstrip()
    return trimmed.startswith("```") or trimmed.startswith("~~~")


def _parse_heading(line: str) -> tuple[int, str] | None:
    trimmed = line.lstrip()
    hashes = len(trimmed) - len(trimmed.lstrip("#"))
    if not 1 <= hashes <= 6:
        return None
    rest = trimmed[hashes:]
    if not rest or not rest[0].isspace():
        return None
    content = rest.lstrip().rstrip("#").rstrip()
    if not content:
        return None
    return hashes, content


def _split_sections(text: str) -> list[_RawSection]:
    sections: list[_RawSection] = []
    stack: dict[int, str] = {}
    buffer: list[str] = []
    buffer_start = 0
    in_fence = False

    def close() -> None:
        nonlocal buffer
        if not buffer:
            return
        breadcrumb = " > ".join(stack.values())
        sections.append(
            _RawSection(
                breadcrumb=breadcrumb,
                body="\n".join(buffer),
                base_offset=buffer_start,
            )
        )
        buffer = []

    for line, line_offset in _lines_with_offsets(text):
        if not buffer:
            leading = len(line) - len(line.lstrip())
            buffer_start = line_offset + leading
        if _is_fence(line):
            in_fence = not in_fence
        heading = None if in_fence else _parse_heading(line)
        if heading is not None:
            close()
            leading = len(line) - len(line.lstrip())
            buffer_start = line_offset + leading
            level, content = heading
            stack = {existing: value for existing, value in stack.items() if existing <= level}
            stack[level] = content
            buffer.append(line)
        else:
            buffer.append(line)
    close()
    return sections


def chunk_markdown(text: str, max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in _split_sections(text):
        raw = section.body
        trimmed = raw.strip()
        if not trimmed:
            continue
        leading = len(raw) - len(raw.lstrip())
        base = section.base_offset + leading
        units = _paragraph_units(trimmed, max_tokens, overlap_tokens)
        if not units:
            continue
        for chunk in _units_to_chunks(
            units, section.breadcrumb, trimmed, max_tokens, overlap_tokens
        ):
            chunk.index = len(chunks)
            chunk.start += base
            chunk.end += base
            chunks.append(chunk)
    return chunks


def chunk_text(text: str, section: str, max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    units = _paragraph_units(text, max_tokens, overlap_tokens)
    return _units_to_chunks(units, section, text, max_tokens, overlap_tokens)


def chunk_file(text: str, rel_path: str, max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    lower = rel_path.lower()
    if lower.endswith(".md") or lower.endswith(".markdown"):
        return chunk_markdown(text, max_tokens, overlap_tokens)
    return chunk_text(text, "", max_tokens, overlap_tokens)
