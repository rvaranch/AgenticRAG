import re
import uuid
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.models import Chunk, PageContent

_HEADING_MAX_LEN = 80
_NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\s+\S")


def _is_heading_candidate(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > _HEADING_MAX_LEN:
        return False
    if stripped.endswith((".", ",", ";")):
        return False
    if _NUMBERED_HEADING_RE.match(stripped):
        return True
    if stripped.isupper():
        return True
    if stripped.istitle():
        return True
    return False


@dataclass
class _PageSpan:
    page_number: int
    start: int
    end: int


def _build_document_text(
    pages: list[PageContent],
) -> tuple[str, list[_PageSpan], list[tuple[int, str]]]:
    """Concatenate page texts and record page offsets + heading candidates."""
    parts: list[str] = []
    spans: list[_PageSpan] = []
    headings: list[tuple[int, str]] = []
    offset = 0

    for page in pages:
        text = page.raw_text
        start = offset
        pos = 0
        for line in text.splitlines(keepends=True):
            stripped_line = line.rstrip("\n")
            if _is_heading_candidate(stripped_line):
                headings.append((start + pos, stripped_line.strip()))
            pos += len(line)

        parts.append(text)
        offset += len(text)
        spans.append(_PageSpan(page.page_number, start, offset))

        parts.append("\n\n")
        offset += 2

    headings.sort(key=lambda h: h[0])
    return "".join(parts), spans, headings


def _page_for_offset(spans: list[_PageSpan], offset: int) -> int:
    for span in spans:
        if span.start <= offset < span.end:
            return span.page_number
    return spans[-1].page_number if spans else 1


def _heading_for_offset(headings: list[tuple[int, str]], offset: int) -> str | None:
    current: str | None = None
    for heading_offset, heading_text in headings:
        if heading_offset > offset:
            break
        current = heading_text
    return current


def chunk_document(pages: list[PageContent], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    if not pages:
        return []

    doc_name = pages[0].doc_name
    full_text, spans, headings = _build_document_text(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = [c for c in splitter.split_text(full_text) if c.strip()]

    chunks: list[Chunk] = []
    search_from = 0
    for index, chunk_text in enumerate(raw_chunks):
        start = full_text.find(chunk_text, search_from)
        if start == -1:
            start = full_text.find(chunk_text)
        if start == -1:
            start = search_from
        end = start + len(chunk_text)
        search_from = start

        start_page = _page_for_offset(spans, start)
        end_page = _page_for_offset(spans, max(start, end - 1))
        page_number = start_page if start_page == end_page else None
        page_range = None if page_number is not None else (start_page, end_page)

        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                doc_name=doc_name,
                chunk_index=index,
                chunk_text=chunk_text.strip(),
                page_number=page_number,
                page_range=page_range,
                section_heading=_heading_for_offset(headings, start),
            )
        )

    return chunks
