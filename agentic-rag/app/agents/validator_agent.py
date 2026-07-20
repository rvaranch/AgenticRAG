import logging
from collections.abc import Callable

from app.agents.schemas import ValidationResult
from app.agents.state import GraphState
from app.core.config import settings
from app.core.llm_client import LLMClient
from app.prompts.loader import PromptRegistry, get_default_registry, log_prompt_used

logger = logging.getLogger(__name__)


def _format_passages(chunks) -> str:
    if not chunks:
        return "(no relevant passages found)"
    return "\n\n".join(
        f"[{scored.chunk.doc_name}, page {scored.chunk.page_number}]\n{scored.chunk.chunk_text}"
        for scored in chunks
    )


def make_validator_node(
    llm_client: LLMClient, prompt_registry: PromptRegistry | None = None
) -> Callable[[GraphState], dict]:
    registry = prompt_registry or get_default_registry()

    def validator_node(state: GraphState) -> dict:
        question = state.get("resolved_query") or state["original_query"]

        template = registry.get("validator")
        log_prompt_used("validator", template)

        system_prompt = template.render_system()
        user_prompt = template.render_user(
            question=question,
            answer=state.get("generated_answer", ""),
            passages=_format_passages(state.get("graded_chunks", [])),
        )
        result = llm_client.generate_structured(system_prompt, user_prompt, ValidationResult)

        update: dict = {"validation_result": result, "validator_feedback": None}

        if result.faithful:
            return update

        retries = state.get("validation_retry_count", 0)
        if retries < settings.max_validation_retries:
            update["validation_retry_count"] = retries + 1
            update["validator_feedback"] = (
                "The previous answer contained unsupported claims: "
                + "; ".join(result.unsupported_claims)
                + f". Notes: {result.notes}. Rewrite the answer using only the given passages."
            )
        else:
            update["generated_answer"] = "not found in provided documents"
            update["citations"] = []

        return update

    return validator_node
