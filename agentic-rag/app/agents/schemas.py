from pydantic import BaseModel, Field


class FollowUpResolution(BaseModel):
    is_follow_up: bool = Field(
        description="Whether the latest question depends on earlier conversation context to be understood"
    )
    resolved_query: str = Field(
        description="A self-contained rewrite of the question; identical to the original if not a follow-up"
    )


class RouterDecision(BaseModel):
    answerable: bool = Field(
        description="Whether the query can plausibly be answered from the internal document corpus"
    )
    sub_queries: list[str] = Field(
        description="Standalone sub-questions if the query is compound; a single-item list otherwise"
    )
    reason: str


class ChunkGrade(BaseModel):
    chunk_id: str
    relevant: bool
    reason: str


class GradingResult(BaseModel):
    grades: list[ChunkGrade]


class Citation(BaseModel):
    doc_name: str
    page_number: int | None = None


class GeneratedAnswer(BaseModel):
    answer: str
    citations: list[Citation]


class CitationExtraction(BaseModel):
    """Citations for an already-generated answer text (used by the streaming
    path, where the answer is produced via plain-text streaming rather than
    the structured tool-use call GeneratedAnswer normally comes from)."""

    citations: list[Citation]


class ValidationResult(BaseModel):
    faithful: bool
    unsupported_claims: list[str]
    notes: str


class RewrittenQuery(BaseModel):
    rewritten_queries: list[str]
    reason: str
