from pydantic import BaseModel

from app.memory.history_summarizer import get_bounded_context, summarize_turns
from app.memory.models import Turn
from app.memory.session_store import InMemorySessionStore


class FakeLLMClient:
    def __init__(self, summary_text: str) -> None:
        self._summary_text = summary_text
        self.calls = 0

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]):
        self.calls += 1
        return response_model(summary=self._summary_text)


def _turn(query: str, answer: str) -> Turn:
    return Turn(query=query, answer=answer)


def test_summarize_turns_returns_existing_summary_when_no_new_turns() -> None:
    llm = FakeLLMClient("unused")
    result = summarize_turns(llm, "existing summary", [])
    assert result == "existing summary"
    assert llm.calls == 0


def test_summarize_turns_calls_llm_when_turns_present() -> None:
    llm = FakeLLMClient("condensed summary")
    result = summarize_turns(llm, None, [_turn("q1", "a1")])
    assert result == "condensed summary"
    assert llm.calls == 1


def test_get_bounded_context_no_condensation_below_limit() -> None:
    store = InMemorySessionStore(max_turns=50)
    store.append_turn("s1", _turn("q1", "a1"))
    store.append_turn("s1", _turn("q2", "a2"))
    llm = FakeLLMClient("should not be used")

    summary, turns = get_bounded_context(store, "s1", llm, turn_limit=6, recent_turns_kept=3)

    assert summary is None
    assert len(turns) == 2
    assert llm.calls == 0


def test_get_bounded_context_condenses_when_over_limit() -> None:
    store = InMemorySessionStore(max_turns=50)
    for i in range(5):
        store.append_turn("s1", _turn(f"q{i}", f"a{i}"))
    llm = FakeLLMClient("condensed summary of the first turns")

    summary, turns = get_bounded_context(store, "s1", llm, turn_limit=3, recent_turns_kept=2)

    assert summary == "condensed summary of the first turns"
    assert [t.query for t in turns] == ["q3", "q4"]
    assert llm.calls == 1

    # persisted state should be trimmed too, so a repeat call doesn't re-summarize
    stored_turns = store.get_turns("s1")
    assert [t.query for t in stored_turns] == ["q3", "q4"]
    assert store.get_summary("s1") == "condensed summary of the first turns"
