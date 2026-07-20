from app.memory.models import Turn
from app.memory.session_store import InMemorySessionStore


def _turn(query: str, answer: str) -> Turn:
    return Turn(query=query, answer=answer)


def test_append_and_get_turns_preserve_order() -> None:
    store = InMemorySessionStore(max_turns=10)
    store.append_turn("s1", _turn("q1", "a1"))
    store.append_turn("s1", _turn("q2", "a2"))

    turns = store.get_turns("s1")

    assert [t.query for t in turns] == ["q1", "q2"]


def test_rolling_window_drops_oldest_turns() -> None:
    store = InMemorySessionStore(max_turns=2)
    store.append_turn("s1", _turn("q1", "a1"))
    store.append_turn("s1", _turn("q2", "a2"))
    store.append_turn("s1", _turn("q3", "a3"))

    turns = store.get_turns("s1")

    assert [t.query for t in turns] == ["q2", "q3"]


def test_sessions_are_isolated() -> None:
    store = InMemorySessionStore(max_turns=10)
    store.append_turn("s1", _turn("q1", "a1"))
    store.append_turn("s2", _turn("q2", "a2"))

    assert [t.query for t in store.get_turns("s1")] == ["q1"]
    assert [t.query for t in store.get_turns("s2")] == ["q2"]


def test_replace_turns_overwrites_window() -> None:
    store = InMemorySessionStore(max_turns=5)
    store.append_turn("s1", _turn("q1", "a1"))
    store.append_turn("s1", _turn("q2", "a2"))

    store.replace_turns("s1", [_turn("q3", "a3")])

    assert [t.query for t in store.get_turns("s1")] == ["q3"]


def test_summary_get_set() -> None:
    store = InMemorySessionStore()
    assert store.get_summary("s1") is None

    store.set_summary("s1", "user asked about leave policy")

    assert store.get_summary("s1") == "user asked about leave policy"


def test_clear_removes_turns_and_summary() -> None:
    store = InMemorySessionStore()
    store.append_turn("s1", _turn("q1", "a1"))
    store.set_summary("s1", "summary")

    store.clear("s1")

    assert store.get_turns("s1") == []
    assert store.get_summary("s1") is None
