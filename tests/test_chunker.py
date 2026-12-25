from __future__ import annotations

from chinchilla_brain_flash_rag_mcp.chunker import chunk_file, chunk_text, count_tokens


def test_markdown_breadcrumbs_fences_and_exact_offsets():
    text = (
        "# Title\n\n"
        "## Namespaces\n\n"
        "Use `ctx.namespace`.\n\n"
        "```bash\n"
        "# not heading\n"
        "x=1\n"
        "```\n\n"
        "After.\n"
    )
    chunks = chunk_file(text, "doc.md", 512, 64)
    assert [chunk.section for chunk in chunks] == ["Title", "Title > Namespaces"]
    assert all(text[chunk.start : chunk.end] == chunk.text for chunk in chunks)
    fenced = next(chunk for chunk in chunks if "```bash" in chunk.text)
    assert fenced.section == "Title > Namespaces"
    assert "# not heading" in fenced.text
    assert all("not heading" not in chunk.section for chunk in chunks)
    assert all(chunk.tokens == count_tokens(chunk.text) for chunk in chunks)


def test_long_paragraph_respects_token_limit_and_overlaps():
    text = " ".join(f"token{i}" for i in range(300))
    chunks = chunk_text(text, "", 60, 10)
    assert len(chunks) > 1
    assert all(chunk.tokens <= 60 for chunk in chunks)
    assert all(text[chunk.start : chunk.end] == chunk.text for chunk in chunks)
    assert all(chunk.tokens == count_tokens(chunk.text) for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.start < current.start < previous.end < current.end
        assert previous.section == current.section == ""


def test_long_markdown_section_keeps_offsets_relative_to_original():
    body = " ".join(f"word{i}" for i in range(200))
    text = "Preamble text.\n\n# Main\n\n" + body
    chunks = chunk_file(text, "guide.md", 40, 8)
    assert any(chunk.section == "" for chunk in chunks)
    assert any(chunk.section == "Main" for chunk in chunks)
    assert all(text[chunk.start : chunk.end] == chunk.text for chunk in chunks)
    assert all(chunk.tokens <= 40 for chunk in chunks)


def test_unicode_text_preserves_exact_offsets():
    text = "😀 emoji résumé " + " ".join(["héllo", "wörld"] * 80)
    chunks = chunk_text(text, "", 25, 6)
    assert len(chunks) > 1
    assert all(text[chunk.start : chunk.end] == chunk.text for chunk in chunks)
    assert all(chunk.tokens <= 25 for chunk in chunks)


def test_empty_and_short_text():
    assert chunk_text("", "", 20, 4) == []
    assert chunk_file("", "empty.txt", 20, 4) == []
    chunks = chunk_file("A short paragraph.", "notes.txt", 20, 4)
    assert len(chunks) == 1
    assert chunks[0].text == "A short paragraph."
    assert chunks[0].section == ""
    assert chunks[0].start == 0
    assert chunks[0].end == len("A short paragraph.")
