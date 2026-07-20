import logging

from pydantic import BaseModel

from app.core.config import settings
from app.core.llm_client import LLMClient
from app.ingestion.models import Chunk

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You write a single short sentence (<= 30 words) that situates a document
chunk within its source document, for a reader who will only ever see this chunk out of
context. Mention the document's likely subject/title and the section the chunk is from, if
identifiable. Do not repeat the chunk's content verbatim — just orient the reader. Return only
the sentence."""


class _ChunkContext(BaseModel):
    context_sentence: str


def contextualize_chunk(llm_client: LLMClient, chunk_text: str, section_heading: str | None, doc_name: str, document_text: str) -> str:
    """Return chunk_text prefixed with an LLM-generated sentence situating it in its document."""
    user_prompt = (
        f"Document excerpt (for context, may be truncated):\n{document_text[:4000]}\n\n"
        f"Chunk to situate (document: {doc_name}"
        + (f", section: {section_heading}" if section_heading else "")
        + f"):\n{chunk_text}"
    )
    try:
        result = llm_client.generate_structured(_SYSTEM_PROMPT, user_prompt, _ChunkContext)
        context_sentence = result.context_sentence.strip()
    except Exception:
        logger.warning("Chunk contextualization failed for doc '%s'; using raw text", doc_name, exc_info=True)
        return chunk_text

    if not context_sentence:
        return chunk_text
    return f"{context_sentence}\n\n{chunk_text}"


_default_contextualizer_client: LLMClient | None = None


def get_default_contextualizer_client() -> LLMClient:
    """A separate, cheaper-model client from the main agents' LLM client —
    contextualization runs once per chunk at ingestion time, so cost/latency
    matter more here than judgment quality."""
    global _default_contextualizer_client
    if _default_contextualizer_client is None:
        from app.core.llm_client import AnthropicLLMClient

        _default_contextualizer_client = AnthropicLLMClient(
            model=settings.contextualizer_model, max_tokens=settings.contextualizer_max_tokens
        )
    return _default_contextualizer_client


def contextualize_chunks(
    chunks: list[Chunk], full_document_text: str, llm_client: LLMClient | None = None
) -> list[Chunk]:
    """Return copies of chunks with contextualized_text populated."""
    if not chunks:
        return []

    client = llm_client or get_default_contextualizer_client()
    return [
        chunk.model_copy(
            update={
                "contextualized_text": contextualize_chunk(
                    client, chunk.chunk_text, chunk.section_heading, chunk.doc_name, full_document_text
                )
            }
        )
        for chunk in chunks
    ]
