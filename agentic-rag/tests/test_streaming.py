import asyncio

from pydantic import BaseModel

from app.agents.generator_agent import extract_citations, stream_generator
from app.agents.graph import stream_graph
from app.agents.schemas import (
    ChunkGrade,
    Citation,
    CitationExtraction,
    GradingResult,
    RewrittenQuery,
    RouterDecision,
    ValidationResult,
)
from app.ingestion.models import Chunk
from app.retrieval.models import ScoredChunk


def _run(agen) -> list:
    async def _collect():
        return [item async for item in agen]

    return asyncio.run(_collect())


class FakeStreamingLLMClient:
    """Queued structured responses by type (like FakeLLMClient elsewhere), plus
    a canned token sequence for stream_text."""

    def __init__(self, responses: dict[type[BaseModel], list[BaseModel]], tokens: list[str]) -> None:
        self._responses = {model: list(queue) for model, queue in responses.items()}
        self._tokens = tokens
        self.stream_calls = 0

    def generate_structured(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]):
        queue = self._responses.get(response_model)
        if not queue:
            raise AssertionError(f"No fake response queued for {response_model.__name__}")
        return queue.pop(0)

    async def stream_text(self, system_prompt: str, user_prompt: str):
        self.stream_calls += 1
        for token in self._tokens:
            yield token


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


# ---- generator_agent streaming pieces ----


def test_stream_generator_yields_tokens_in_order() -> None:
    llm = FakeStreamingLLMClient(responses={}, tokens=["Hello", " ", "world"])
    state = {"original_query": "q", "graded_chunks": [], "chat_history": []}

    tokens = _run(stream_generator(llm, state))

    assert tokens == ["Hello", " ", "world"]
    assert llm.stream_calls == 1


def test_extract_citations_uses_citation_extraction_schema() -> None:
    llm = FakeStreamingLLMClient(
        responses={CitationExtraction: [CitationExtraction(citations=[Citation(doc_name="policy.pdf", page_number=2)])]},
        tokens=[],
    )
    chunk = _make_scored_chunk("c1", "some passage", doc_name="policy.pdf", page=2)
    state = {"original_query": "q", "graded_chunks": [chunk]}

    citations = extract_citations(llm, state, "the answer text")

    assert citations == [Citation(doc_name="policy.pdf", page_number=2)]


# ---- stream_graph ----


def test_stream_graph_streams_tokens_then_single_done_event() -> None:
    chunk = _make_scored_chunk("c1", "20 days of annual leave.", page=1)

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        return [chunk]

    responses = {
        RouterDecision: [RouterDecision(answerable=True, sub_queries=["leave days"], reason="in scope")],
        GradingResult: [GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=True, reason="answers directly")])],
        CitationExtraction: [CitationExtraction(citations=[Citation(doc_name="policy.pdf", page_number=1)])],
        ValidationResult: [ValidationResult(faithful=True, unsupported_claims=[], notes="ok")],
    }
    llm = FakeStreamingLLMClient(responses=responses, tokens=["You get ", "20 days ", "per year."])

    events = _run(
        stream_graph(_initial_state("How many leave days?"), llm_client=llm, retrieve_fn=fake_retrieve)
    )

    token_events = [e for e in events if e["type"] == "token"]
    done_events = [e for e in events if e["type"] == "done"]

    assert [e["text"] for e in token_events] == ["You get ", "20 days ", "per year."]
    assert len(done_events) == 1
    assert done_events[0]["answer"] == "You get 20 days per year."
    assert done_events[0]["citations"] == [Citation(doc_name="policy.pdf", page_number=1)]
    assert done_events[0]["validation_result"].faithful is True
    # done must come after every token, never interleaved
    assert events[-1]["type"] == "done"


def test_stream_graph_out_of_scope_short_circuits_with_no_tokens() -> None:
    responses = {RouterDecision: [RouterDecision(answerable=False, sub_queries=[], reason="not in scope")]}
    llm = FakeStreamingLLMClient(responses=responses, tokens=["should", "not", "stream"])

    def fail_retrieve(query: str, **kwargs):
        raise AssertionError("retriever should not run for an out-of-scope query")

    events = _run(stream_graph(_initial_state("what's the weather?"), llm_client=llm, retrieve_fn=fail_retrieve))

    assert len(events) == 1
    assert events[0]["type"] == "done"
    assert events[0]["answer"] == "This question appears to be outside the scope of the available documents."
    assert llm.stream_calls == 0


def test_stream_graph_runs_grader_retry_loop_before_streaming() -> None:
    irrelevant_chunk = _make_scored_chunk("c1", "Unrelated text about parking.", page=1)
    relevant_chunk = _make_scored_chunk("c2", "New employees have a 90 day probation period.", page=2)
    call_count = {"n": 0}

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        call_count["n"] += 1
        return [irrelevant_chunk] if call_count["n"] == 1 else [relevant_chunk]

    responses = {
        RouterDecision: [RouterDecision(answerable=True, sub_queries=["probation period"], reason="in scope")],
        GradingResult: [
            GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=False, reason="off topic")]),
            GradingResult(grades=[ChunkGrade(chunk_id="c2", relevant=True, reason="answers directly")]),
        ],
        RewrittenQuery: [RewrittenQuery(rewritten_queries=["probation period new employees"], reason="specific")],
        CitationExtraction: [CitationExtraction(citations=[])],
        ValidationResult: [ValidationResult(faithful=True, unsupported_claims=[], notes="ok")],
    }
    llm = FakeStreamingLLMClient(responses=responses, tokens=["90 days."])

    events = _run(
        stream_graph(_initial_state("What is the probation period?"), llm_client=llm, retrieve_fn=fake_retrieve)
    )

    assert call_count["n"] == 2
    assert llm.stream_calls == 1
    done = [e for e in events if e["type"] == "done"][0]
    assert done["answer"] == "90 days."


def test_stream_graph_does_not_regenerate_on_validation_failure() -> None:
    # Unlike the compiled (non-streaming) graph, stream_graph must NOT loop
    # back to the generator on a failed validation — tokens already sent to
    # the client can't be un-sent.
    chunk = _make_scored_chunk("c1", "some passage", page=1)

    def fake_retrieve(query: str, **kwargs) -> list[ScoredChunk]:
        return [chunk]

    responses = {
        RouterDecision: [RouterDecision(answerable=True, sub_queries=["q"], reason="in scope")],
        GradingResult: [GradingResult(grades=[ChunkGrade(chunk_id="c1", relevant=True, reason="ok")])],
        CitationExtraction: [CitationExtraction(citations=[])],
        ValidationResult: [ValidationResult(faithful=False, unsupported_claims=["x"], notes="unsupported claim")],
    }
    llm = FakeStreamingLLMClient(responses=responses, tokens=["a possibly unfaithful answer"])

    events = _run(stream_graph(_initial_state("q"), llm_client=llm, retrieve_fn=fake_retrieve))

    assert llm.stream_calls == 1  # streamed exactly once, no retry
    done = [e for e in events if e["type"] == "done"][0]
    assert done["validation_result"].faithful is False
    assert done["answer"] == "a possibly unfaithful answer"
