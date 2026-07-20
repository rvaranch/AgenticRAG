from datetime import datetime

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    doc_name: str
    page_number: int
    raw_text: str
    title: str | None = None
    creation_date: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_name: str
    chunk_index: int
    chunk_text: str
    contextualized_text: str | None = None  # chunk_text prefixed with an LLM-generated
    # situating sentence (see app/ingestion/contextualizer.py); used for embedding/BM25
    # indexing, while chunk_text stays the raw text used for citation/display.
    page_number: int | None = None
    page_range: tuple[int, int] | None = None
    section_heading: str | None = None
    doc_category: str | None = None
    effective_date: str | None = None
    ingestion_timestamp: datetime | None = None
