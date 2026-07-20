import logging
from collections.abc import Callable

from app.agents.schemas import GradingResult, RewrittenQuery
from app.agents.state import GraphState
from app.core.llm_client import LLMClient
from app.prompts.loader import PromptRegistry, get_default_registry, log_prompt_used

logger = logging.getLogger(__name__)


def _format_passages(chunks) -> str:
    return "\n\n".join(
        f"chunk_id: {scored.chunk.chunk_id}\ntext: {scored.chunk.chunk_text}" for scored in chunks
    )


def make_grader_node(
    llm_client: LLMClient, prompt_registry: PromptRegistry | None = None
) -> Callable[[GraphState], dict]:
    registry = prompt_registry or get_default_registry()

    def grader_node(state: GraphState) -> dict:
        retrieved = state.get("retrieved_chunks", [])
        if not retrieved:
            return {"graded_chunks": [], "relevance_score": 0.0}

        question = state.get("resolved_query") or state["original_query"]

        template = registry.get("grader")
        log_prompt_used("grader", template)

        system_prompt = template.render_system()
        user_prompt = template.render_user(question=question, passages=_format_passages(retrieved))
        result = llm_client.generate_structured(system_prompt, user_prompt, GradingResult)

        relevant_ids = {grade.chunk_id for grade in result.grades if grade.relevant}
        graded_chunks = [sc for sc in retrieved if sc.chunk.chunk_id in relevant_ids]
        relevance_score = len(graded_chunks) / len(retrieved)

        return {"graded_chunks": graded_chunks, "relevance_score": relevance_score}

    return grader_node


def make_query_rewrite_node(
    llm_client: LLMClient, prompt_registry: PromptRegistry | None = None
) -> Callable[[GraphState], dict]:
    registry = prompt_registry or get_default_registry()

    def query_rewrite_node(state: GraphState) -> dict:
        question = state.get("resolved_query") or state["original_query"]

        template = registry.get("query_rewriter")
        log_prompt_used("query_rewriter", template)

        system_prompt = template.render_system()
        user_prompt = template.render_user(
            question=question,
            sub_queries=state.get("sub_queries"),
            relevance_score=f"{state.get('relevance_score', 0.0):.2f}",
        )
        rewritten = llm_client.generate_structured(system_prompt, user_prompt, RewrittenQuery)

        return {
            "sub_queries": rewritten.rewritten_queries or [question],
            "retry_count": state.get("retry_count", 0) + 1,
        }

    return query_rewrite_node
