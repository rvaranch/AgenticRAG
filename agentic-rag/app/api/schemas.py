from datetime import datetime

from pydantic import BaseModel, Field, field_validator

# ---- Documents ----


class DocumentIngestResult(BaseModel):
    doc_name: str
    num_pages: int
    num_chunks: int


class IngestResponse(BaseModel):
    num_documents: int
    num_chunks: int
    avg_chunk_size: float
    documents: list[DocumentIngestResult]


class DocumentInfo(BaseModel):
    doc_name: str
    doc_category: str | None
    chunk_count: int
    ingestion_timestamp: datetime | None


class DeleteDocumentResponse(BaseModel):
    doc_name: str
    chunks_removed: int


# ---- Chat ----


class ChatRequest(BaseModel):
    session_id: str | None = None
    query: str
    doc_category: str | None = None  # optional trace-tagging hint; not used to filter retrieval
    stream: bool = False  # when true, POST /chat responds with an SSE token stream instead of JSON

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty")
        return value


class CitationOut(BaseModel):
    doc_name: str
    page_number: int | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    session_id: str
    turn_id: str


class HistoryTurn(BaseModel):
    turn_id: str
    query: str
    answer: str
    citations: list[CitationOut]
    timestamp: datetime


class HistoryResponse(BaseModel):
    session_id: str
    summary: str | None
    turns: list[HistoryTurn]


# ---- Feedback ----


class FeedbackRequest(BaseModel):
    session_id: str
    turn_id: str
    rating: int = Field(ge=1, le=5, description="1 (poor) to 5 (excellent)")
    comment: str | None = None


class FeedbackResponse(BaseModel):
    feedback_id: str
    session_id: str
    turn_id: str
