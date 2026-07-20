from pydantic import BaseModel

from app.agents.graph import build_agentic_rag_graph
from app.agents.schemas import (
    ChunkGrade,
    Citation,
    FollowUpResolution,
    GeneratedAnswer,
    GradingResult,
    RewrittenQuery,
    RouterDecision,
    ValidationResult,
)
from app.ingestion.models import Chunk
from app.memory.models import Turn
from app.memory.session_store import InMemorySessionStore
from app.retrieval.models import ScoredChunk


class FakeLLMClient:
    """Returns queued canned responses keyed by response_model, in call order."""

    def __init__(self, responses: dict[type[BaseModel], list[BaseModel]]) -> None:
        self._responses = {model: list(queue) for model, queue in responses.items()}

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]):
        queue = self._responses.get(response_model)
        if not queue:
            raise AssertionError(f"No fake response queued for {response_model.__name__}")
        return queue.pop(0)


def _make_scored_chunk(chunk_id: str, text: str, doc_name: str = "policy.pdf", page: int = 1) -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_name=doc_name, chunk_index=0, chunk_text=text, page_number=page)
    return ScoredChunk(chunk=chunk, score=1.0, retrieval_method="hybrid")


def _initial_state(query: str) -> dict:
    return {
        "original_query": query,
        "chat_history": [],
        "retry_count": 0,
        "validation_retry_count": 0,
    }


def test_graph_happy_path() -> None:
    chunk = _make_scored_chunk("c1", "Employees get 20 days of annual leave per year.", page=3)

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        return [chunk]

    responses = {
        RouterDecision: [
            RouterDecision(answerable=True, sub_queries=["How many days of annual leave?"], reason="in scope")
        ],
        GradingResult: [GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=True, reason="directly answers")])],
        GeneratedAnswer: [
            GeneratedAnswer(
                answer="You get 20 days of annual leave per year.",
                citations=[Citation(doc_name="policy.pdf", page_number=3)],
            )
        ],
        ValidationResult: [ValidationResult(faithful=True, unsupported_claims=[], notes="ok")],
    }
    graph = build_agentic_rag_graph(llm_client=FakeLLMClient(responses), retrieve_fn=fake_retrieve)

    result = graph.invoke(_initial_state("How many days of annual leave?"))

    assert result["generated_answer"] == "You get 20 days of annual leave per year."
    assert result["citations"][0].doc_name == "policy.pdf"
    assert result["retry_count"] == 0
    assert result["validation_retry_count"] == 0


def test_graph_out_of_scope_short_circuits() -> None:
    responses = {
        RouterDecision: [RouterDecision(answerable=False, sub_queries=[], reason="not about documents")],
    }

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        raise AssertionError("retriever should not run for an out-of-scope query")

    graph = build_agentic_rag_graph(llm_client=FakeLLMClient(responses), retrieve_fn=fake_retrieve)

    result = graph.invoke(_initial_state("What's the weather today?"))

    assert result["generated_answer"] == "This question appears to be outside the scope of the available documents."
    assert result["sub_queries"] == []


def test_graph_grader_retry_then_success() -> None:
    irrelevant_chunk = _make_scored_chunk("c1", "Unrelated text about parking.", page=1)
    relevant_chunk = _make_scored_chunk("c2", "New employees have a 90 day probation period.", page=2)

    call_count = {"n": 0}

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        call_count["n"] += 1
        return [irrelevant_chunk] if call_count["n"] == 1 else [relevant_chunk]

    responses = {
        RouterDecision: [
            RouterDecision(answerable=True, sub_queries=["What is the probation period?"], reason="in scope")
        ],
        GradingResult: [
            GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=False, reason="off topic")]),
            GradingResult(grades=[ChunkGrade(chunk_id="c2", relevant=True, reason="answers directly")]),
        ],
        RewrittenQuery: [
            RewrittenQuery(rewritten_queries=["probation period new employees"], reason="more specific phrasing")
        ],
        GeneratedAnswer: [
            GeneratedAnswer(
                answer="The probation period is 90 days.",
                citations=[Citation(doc_name="policy.pdf", page_number=2)],
            )
        ],
        ValidationResult: [ValidationResult(faithful=True, unsupported_claims=[], notes="ok")],
    }
    graph = build_agentic_rag_graph(llm_client=FakeLLMClient(responses), retrieve_fn=fake_retrieve)

    result = graph.invoke(_initial_state("What is the probation period?"))

    assert result["retry_count"] == 1
    assert result["generated_answer"] == "The probation period is 90 days."
    assert call_count["n"] == 2


def test_graph_validator_retry_exhausted_falls_back() -> None:
    chunk = _make_scored_chunk("c1", "Travel requires manager approval two weeks in advance.", page=1)

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        return [chunk]

    responses = {
        RouterDecision: [RouterDecision(answerable=True, sub_queries=["travel approval"], reason="in scope")],
        GradingResult: [GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=True, reason="relevant")])],
        GeneratedAnswer: [
            GeneratedAnswer(
                answer="Travel requires approval one week in advance.",
                citations=[Citation(doc_name="travel.pdf", page_number=1)],
            ),
            GeneratedAnswer(
                answer="Travel requires approval one month in advance.",
                citations=[Citation(doc_name="travel.pdf", page_number=1)],
            ),
        ],
        ValidationResult: [
            ValidationResult(faithful=False, unsupported_claims=["one week in advance"], notes="passage says two weeks"),
            ValidationResult(faithful=False, unsupported_claims=["one month in advance"], notes="passage says two weeks"),
        ],
    }
    graph = build_agentic_rag_graph(llm_client=FakeLLMClient(responses), retrieve_fn=fake_retrieve)

    result = graph.invoke(_initial_state("How far in advance must I request travel approval?"))

    assert result["generated_answer"] == "not found in provided documents"
    assert result["citations"] == []
    assert result["validation_retry_count"] == 1


def test_graph_resolves_follow_up_via_session_store() -> None:
    session_store = InMemorySessionStore()
    session_store.append_turn(
        "session-1",
        Turn(query="What is the probation period for new employees?", answer="90 days."),
    )

    chunk = _make_scored_chunk("c1", "Contractors serve a 30 day probation period.", page=4)
    seen_queries: list[str] = []

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        seen_queries.append(query)
        return [chunk]

    responses = {
        FollowUpResolution: [
            FollowUpResolution(
                is_follow_up=True,
                resolved_query="What is the probation period for contractors?",
            )
        ],
        RouterDecision: [
            RouterDecision(
                answerable=True,
                sub_queries=["What is the probation period for contractors?"],
                reason="in scope, follow-up resolved",
            )
        ],
        GradingResult: [GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=True, reason="answers directly")])],
        GeneratedAnswer: [
            GeneratedAnswer(
                answer="Contractors serve a 30 day probation period.",
                citations=[Citation(doc_name="policy.pdf", page_number=4)],
            )
        ],
        ValidationResult: [ValidationResult(faithful=True, unsupported_claims=[], notes="ok")],
    }
    graph = build_agentic_rag_graph(
        llm_client=FakeLLMClient(responses), retrieve_fn=fake_retrieve, session_store=session_store
    )

    state = _initial_state("what about contractors?")
    state["session_id"] = "session-1"
    result = graph.invoke(state)

    assert result["resolved_query"] == "What is the probation period for contractors?"
    assert seen_queries == ["What is the probation period for contractors?"]
    assert result["generated_answer"] == "Contractors serve a 30 day probation period."
    assert result["chat_history"] == [
        {"role": "user", "content": "What is the probation period for new employees?"},
        {"role": "assistant", "content": "90 days."},
    ]
