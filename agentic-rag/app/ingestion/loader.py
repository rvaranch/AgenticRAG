from pathlib import Path

import fitz  # PyMuPDF

from app.ingestion.models import PageContent


def _pages_from_document(pdf: fitz.Document, doc_name: str) -> list[PageContent]:
    meta = pdf.metadata or {}
    title = meta.get("title") or None
    creation_date = meta.get("creationDate") or None
    extra_metadata = {
        key: value for key, value in meta.items() if value and key not in {"title", "creationDate"}
    }

    return [
        PageContent(
            doc_name=doc_name,
            page_number=page_index + 1,
            raw_text=page.get_text("text"),
            title=title,
            creation_date=creation_date,
            metadata=extra_metadata,
        )
        for page_index, page in enumerate(pdf)
    ]


def load_pdf(file_path: str) -> list[PageContent]:
    doc_name = Path(file_path).name
    with fitz.open(file_path) as pdf:
        return _pages_from_document(pdf, doc_name)


def load_pdf_bytes(data: bytes, doc_name: str) -> list[PageContent]:
    """Load a PDF already in memory (e.g. an uploaded file), without touching disk."""
    with fitz.open(stream=data, filetype="pdf") as pdf:
        return _pages_from_document(pdf, doc_name)
