import logging
from collections.abc import Callable

from app.agents.schemas import FollowUpResolution, RouterDecision
from app.agents.state import ChatMessage, GraphState
from app.core.llm_client import LLMClient
from app.memory.history_summarizer import get_bounded_context
from app.memory.session_store import SessionStore
from app.prompts.loader import PromptRegistry, get_default_registry, log_prompt_used

logger = logging.getLogger(__name__)


def _format_chat_history(history: list[ChatMessage]) -> str:
    if not history:
        return "(no prior turns)"
    return "\n".join(f"{message['role']}: {message['content']}" for message in history)


def _resolve_follow_up(
    llm_client: LLMClient,
    registry: PromptRegistry,
    query: str,
    history: list[ChatMessage],
) -> str:
    if not history:
        return query

    template = registry.get("follow_up_resolver")
    log_prompt_used("follow_up_resolver", template)

    system_prompt = template.render_system()
    user_prompt = template.render_user(history=_format_chat_history(history), query=query)

    resolution = llm_client.generate_structured(system_prompt, user_prompt, FollowUpResolution)
    return resolution.resolved_query if resolution.is_follow_up else query


def _turns_to_chat_history(summary: str | None, turns: list) -> list[ChatMessage]:
    history: list[ChatMessage] = []
    if summary:
        history.append({"role": "system", "content": f"Summary of earlier conversation: {summary}"})
    for turn in turns:
        history.append({"role": "user", "content": turn.query})
        history.append({"role": "assistant", "content": turn.answer})
    return history


def make_router_node(
    llm_client: LLMClient,
    session_store: SessionStore | None = None,
    prompt_registry: PromptRegistry | None = None,
) -> Callable[[GraphState], dict]:
    registry = prompt_registry or get_default_registry()

    def router_node(state: GraphState) -> dict:
        history = state.get("chat_history") or []
        session_id = state.get("session_id")

        if not history and session_store is not None and session_id:
            summary, turns = get_bounded_context(session_store, session_id, llm_client)
            history = _turns_to_chat_history(summary, turns)

        resolved_query = _resolve_follow_up(llm_client, registry, state["original_query"], history)

        template = registry.get("router")
        log_prompt_used("router", template)

        system_prompt = template.render_system()
        user_prompt = template.render_user(history=_format_chat_history(history), query=resolved_query)
        decision = llm_client.generate_structured(system_prompt, user_prompt, RouterDecision)

        update: dict = {"chat_history": history, "resolved_query": resolved_query}

        if not decision.answerable:
            update.update(
                {
                    "sub_queries": [],
                    "generated_answer": "This question appears to be outside the scope of the available documents.",
                    "citations": [],
                }
            )
            return update

        update["sub_queries"] = decision.sub_queries or [resolved_query]
        return update

    return router_node
