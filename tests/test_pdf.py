from __future__ import annotations

from pathlib import Path

from conftest import make_config

from chinchilla_brain_flash_rag_mcp.index import build
from chinchilla_brain_flash_rag_mcp.pdf import extract_pdf_pages
from chinchilla_brain_flash_rag_mcp.search import run_search


def write_text_pdf(path: Path, text: str) -> None:
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream"),
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode())
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode()
    )
    path.write_bytes(pdf)


def test_pdf_extraction_and_page_numbers(tmp_path, embedding_server):
    pdf_path = tmp_path / "sample.pdf"
    write_text_pdf(pdf_path, "Hello alpha PDF")
    extraction = extract_pdf_pages(pdf_path)
    assert len(extraction.pages) == 1
    assert extraction.pages[0].page == 1
    assert "Hello alpha PDF" in extraction.pages[0].text

    project = tmp_path / "project"
    documents = project / "documents"
    documents.mkdir(parents=True)
    write_text_pdf(documents / "sample.pdf", "Hello alpha PDF")
    cfg = make_config(project, embedding_server)
    stats = build(cfg)
    assert stats.files_added == 1
    response = run_search(cfg, "alpha", top_k=3)
    assert response["count"] >= 1
    result = response["results"][0]
    assert result["file"] == "documents/sample.pdf"
    assert result["page"] == 1
    assert result["section"] == ""
    assert "alpha" in result["text"].lower()


def test_invalid_pdf_is_skipped_without_failing_build(tmp_path, embedding_server):
    project = tmp_path / "project"
    documents = project / "documents"
    documents.mkdir(parents=True)
    (documents / "broken.pdf").write_bytes(b"not a real PDF")
    (documents / "good.md").write_text("# Good\n\nUsable content.\n", encoding="utf-8")
    cfg = make_config(project, embedding_server)
    stats = build(cfg)
    assert stats.files_added == 1
    assert any(skipped.startswith("documents/broken.pdf:") for skipped in stats.skipped)
    response = run_search(cfg, "usable", top_k=3)
    assert response["count"] >= 1
    assert response["results"][0]["file"] == "documents/good.md"
