import logging
from collections.abc import AsyncIterator, Callable

from app.agents.schemas import Citation, CitationExtraction, GeneratedAnswer
from app.agents.state import ChatMessage, GraphState
from app.core.llm_client import LLMClient
from app.prompts.loader import PromptRegistry, get_default_registry, log_prompt_used

logger = logging.getLogger(__name__)


def _format_history(history: list[ChatMessage]) -> str:
    if not history:
        return "(no prior turns)"
    return "\n".join(f"{message['role']}: {message['content']}" for message in history)


def _format_passages(chunks) -> str:
    if not chunks:
        return "(no relevant passages found)"
    return "\n\n".join(
        f"[{scored.chunk.doc_name}, page {scored.chunk.page_number}]\n{scored.chunk.chunk_text}"
        for scored in chunks
    )


def make_generator_node(
    llm_client: LLMClient, prompt_registry: PromptRegistry | None = None
) -> Callable[[GraphState], dict]:
    registry = prompt_registry or get_default_registry()

    def generator_node(state: GraphState) -> dict:
        question = state.get("resolved_query") or state["original_query"]

        template = registry.get("generator")
        log_prompt_used("generator", template)

        system_prompt = template.render_system()
        user_prompt = template.render_user(
            history=_format_history(state.get("chat_history", [])),
            question=question,
            passages=_format_passages(state.get("graded_chunks", [])),
            feedback=state.get("validator_feedback"),
        )
        result = llm_client.generate_structured(system_prompt, user_prompt, GeneratedAnswer)
        return {"generated_answer": result.answer, "citations": result.citations}

    return generator_node


async def stream_generator(
    llm_client: LLMClient,
    state: GraphState,
    prompt_registry: PromptRegistry | None = None,
) -> AsyncIterator[str]:
    """Stream the answer as plain-text tokens. Citations are NOT produced here —
    they depend on the complete answer, so extract_citations() runs separately
    once the caller has assembled the full streamed text."""
    registry = prompt_registry or get_default_registry()
    question = state.get("resolved_query") or state["original_query"]

    template = registry.get("generator_stream")
    log_prompt_used("generator_stream", template)

    system_prompt = template.render_system()
    user_prompt = template.render_user(
        history=_format_history(state.get("chat_history", [])),
        question=question,
        passages=_format_passages(state.get("graded_chunks", [])),
        feedback=state.get("validator_feedback"),
    )

    async for token in llm_client.stream_text(system_prompt, user_prompt):
        yield token


def extract_citations(
    llm_client: LLMClient,
    state: GraphState,
    answer_text: str,
    prompt_registry: PromptRegistry | None = None,
) -> list[Citation]:
    registry = prompt_registry or get_default_registry()

    template = registry.get("citation_extractor")
    log_prompt_used("citation_extractor", template)

    system_prompt = template.render_system()
    user_prompt = template.render_user(
        answer=answer_text, passages=_format_passages(state.get("graded_chunks", []))
    )
    result = llm_client.generate_structured(system_prompt, user_prompt, CitationExtraction)
    return result.citations
