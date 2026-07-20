from typing import TypedDict

from app.agents.schemas import Citation, ValidationResult
from app.retrieval.models import ScoredChunk


class ChatMessage(TypedDict):
    role: str
    content: str


class GraphState(TypedDict, total=False):
    original_query: str
    sub_queries: list[str]

    # Session identity for memory lookups, and the router's self-contained
    # rewrite of original_query (identical to it when there's no follow-up
    # context to resolve). Downstream nodes prompt on resolved_query so a
    # follow-up like "what about contractors?" retrieves and answers correctly.
    session_id: str | None
    resolved_query: str

    # RBAC: doc_category values the authenticated user is allowed to see,
    # seeded by the API layer from CurrentUser.allowed_categories. Read by
    # retriever_agent.py and enforced as a mandatory filter in retrieve() —
    # an empty list means "no categories granted", not "unrestricted".
    allowed_categories: list[str] | None

    retrieved_chunks: list[ScoredChunk]
    graded_chunks: list[ScoredChunk]
    relevance_score: float
    generated_answer: str
    citations: list[Citation]
    validation_result: ValidationResult | None
    retry_count: int
    chat_history: list[ChatMessage]

    # Internal bookkeeping for the validator's separate retry loop (grader/rewrite
    # retries are tracked via retry_count; kept distinct so validator retries
    # don't starve the grader's own retry budget or vice versa).
    validation_retry_count: int
    validator_feedback: str | None

    # Opaque per-request Langfuse trace handle (or None if tracing is disabled),
    # seeded into the initial state by the /chat endpoint. Nodes never read or
    # branch on it directly; app.observability.tracing.instrument_node() picks
    # it up to attach each node's execution as a child span of this trace.
    _langfuse_trace: object | None
