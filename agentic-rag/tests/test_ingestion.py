import fitz

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_pdf
from app.ingestion.metadata import enrich_metadata
from app.ingestion.models import PageContent


def _make_pdf(path: str) -> None:
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "1. Introduction")
    page1.insert_text((72, 100), "This policy explains the leave process. " * 20)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "2. Eligibility")
    page2.insert_text((72, 100), "Employees become eligible after ninety days. " * 20)
    doc.set_metadata({"title": "Leave Policy", "creationDate": "D:20260101000000"})
    doc.save(path)
    doc.close()


def test_load_pdf(tmp_path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    _make_pdf(str(pdf_path))

    pages = load_pdf(str(pdf_path))

    assert len(pages) == 2
    assert pages[0].doc_name == "policy.pdf"
    assert pages[0].page_number == 1
    assert pages[0].title == "Leave Policy"
    assert "Introduction" in pages[0].raw_text
    assert pages[1].page_number == 2


def test_chunk_document_assigns_pages_and_headings() -> None:
    pages = [
        PageContent(doc_name="doc.pdf", page_number=1, raw_text="1. Introduction\n" + "Intro text. " * 50),
        PageContent(doc_name="doc.pdf", page_number=2, raw_text="2. Eligibility\n" + "Eligibility text. " * 50),
    ]

    chunks = chunk_document(pages, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    assert all(c.doc_name == "doc.pdf" for c in chunks)
    assert all(c.chunk_index == i for i, c in enumerate(chunks))
    assert any(c.section_heading == "1. Introduction" for c in chunks)
    assert any(c.section_heading == "2. Eligibility" for c in chunks)
    for c in chunks:
        assert c.page_number is not None or c.page_range is not None


def test_enrich_metadata() -> None:
    pages = [PageContent(doc_name="doc.pdf", page_number=1, raw_text="Some text. " * 30)]
    chunk = chunk_document(pages, chunk_size=100, chunk_overlap=20)[0]

    enriched = enrich_metadata(chunk, doc_category="HR", effective_date="2026-01-01")

    assert enriched.doc_category == "HR"
    assert enriched.effective_date == "2026-01-01"
    assert enriched.ingestion_timestamp is not None
    assert chunk.doc_category is None  # original untouched
