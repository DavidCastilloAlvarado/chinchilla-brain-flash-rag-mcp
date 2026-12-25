"""Page-by-page PDF text extraction with graceful handling of bad files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class PdfPage:
    page: int
    text: str


@dataclass
class PdfExtraction:
    pages: list[PdfPage] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def extract_pdf_pages(path: Path) -> PdfExtraction:
    extraction = PdfExtraction()
    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - malformed PDFs can raise many types
                extraction.skipped.append(f"could not decrypt PDF: {exc}")
                return extraction
            if not decrypted:
                extraction.skipped.append("encrypted PDF (password required)")
                return extraction
    except Exception as exc:  # noqa: BLE001 - malformed PDFs can raise many types
        extraction.skipped.append(f"could not extract PDF text: {exc}")
        return extraction

    for index, page in enumerate(reader.pages):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:  # noqa: BLE001 - pypdf parser errors are varied
            extraction.skipped.append(f"could not extract page {index + 1}: {exc}")
            continue
        if text:
            extraction.pages.append(PdfPage(page=index + 1, text=text))

    if not extraction.pages:
        if not extraction.skipped:
            extraction.skipped.append("no extractable text (empty, scanned or image-only PDF?)")
    return extraction
