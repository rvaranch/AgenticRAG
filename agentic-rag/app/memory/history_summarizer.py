from pydantic import BaseModel

from app.core.config import settings
from app.core.llm_client import LLMClient
from app.memory.models import Turn
from app.memory.session_store import SessionStore

_SUMMARY_SYSTEM_PROMPT = """You maintain a running summary of an ongoing conversation between a \
user and a document Q&A assistant. Given the existing summary (if any) and the next batch of \
turns, produce an updated summary that preserves the facts, entities, and open threads a reader \
would need to understand later follow-up questions. Keep it concise (a few sentences)."""


class _SummaryUpdate(BaseModel):
    summary: str


def summarize_turns(llm_client: LLMClient, existing_summary: str | None, turns: list[Turn]) -> str:
    if not turns:
        return existing_summary or ""

    turns_text = "\n".join(f"User: {turn.query}\nAssistant: {turn.answer}" for turn in turns)
    user_prompt = (
        f"Existing summary: {existing_summary or '(none yet)'}\n\nNew turns to fold in:\n{turns_text}"
    )
    result = llm_client.generate_structured(_SUMMARY_SYSTEM_PROMPT, user_prompt, _SummaryUpdate)
    return result.summary


def get_bounded_context(
    session_store: SessionStore,
    session_id: str,
    llm_client: LLMClient,
    turn_limit: int | None = None,
    recent_turns_kept: int | None = None,
) -> tuple[str | None, list[Turn]]:
    """Return (summary, recent_turns) bounded for prompt use.

    When stored history exceeds turn_limit, the oldest turns are condensed into
    the running summary and the store is trimmed to the most recent
    recent_turns_kept turns, so both the prompt and the persisted state stay bounded.
    """
    limit = turn_limit if turn_limit is not None else settings.history_summary_turn_limit
    keep = recent_turns_kept if recent_turns_kept is not None else settings.history_recent_turns_kept

    turns = session_store.get_turns(session_id)
    summary = session_store.get_summary(session_id)

    if len(turns) > limit:
        split_at = len(turns) - keep
        to_condense, remaining = turns[:split_at], turns[split_at:]
        summary = summarize_turns(llm_client, summary, to_condense)
        session_store.set_summary(session_id, summary)
        session_store.replace_turns(session_id, remaining)
        turns = remaining

    return summary, turns
