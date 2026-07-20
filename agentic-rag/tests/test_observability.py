import pytest

from app.core.llm_client import _record_usage
from app.ingestion.models import Chunk
from app.observability import tracing
from app.observability.tracing import end_trace, get_langfuse_client, instrument_node, start_trace
from app.prompts.loader import PromptTemplate, log_prompt_used
from app.retrieval.models import ScoredChunk


class FakeSpan:
    def __init__(self, name: str, input: dict | None, metadata: dict | None) -> None:
        self.name = name
        self.input = input
        self.start_metadata = metadata
        self.output = None
        self.end_metadata = None
        self.level = None
        self.status_message = None
        self.ended = False

    def end(self, output=None, metadata=None, level=None, status_message=None) -> None:
        self.output = output
        self.end_metadata = metadata
        self.level = level
        self.status_message = status_message
        self.ended = True


class FakeTrace:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self.updated_output = None

    def span(self, name: str, input: dict | None = None, metadata: dict | None = None) -> FakeSpan:
        span = FakeSpan(name, input, metadata)
        self.spans.append(span)
        return span

    def update(self, output=None) -> None:
        self.updated_output = output


def _make_template(name: str = "grader", version: str = "1.0") -> PromptTemplate:
    return PromptTemplate(
        name=name, version=version, description="d", system_prompt="s", user_prompt_template="u"
    )


def _make_scored_chunk(chunk_id: str) -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_name="policy.pdf", chunk_index=0, chunk_text="some text")
    return ScoredChunk(chunk=chunk, score=0.9, retrieval_method="hybrid")


def test_instrument_node_passthrough_when_no_trace() -> None:
    def node_fn(state: dict) -> dict:
        return {"foo": "bar"}

    wrapped = instrument_node("test", node_fn)
    result = wrapped({"original_query": "q"})

    assert result == {"foo": "bar"}


def test_instrument_node_creates_span_with_expected_metadata() -> None:
    def node_fn(state: dict) -> dict:
        log_prompt_used("grader", _make_template())
        _record_usage(15, 25)
        return {"relevance_score": 1.0, "graded_chunks": [_make_scored_chunk("c1")]}

    wrapped = instrument_node("grader", node_fn)
    trace = FakeTrace()
    state = {
        "original_query": "q",
        "retry_count": 1,
        "validation_retry_count": 0,
        "retrieved_chunks": [_make_scored_chunk("c1"), _make_scored_chunk("c2")],
        "_langfuse_trace": trace,
    }

    result = wrapped(state)

    assert result["relevance_score"] == 1.0
    assert len(trace.spans) == 1
    span = trace.spans[0]

    assert span.name == "grader"
    assert span.input["original_query"] == "q"
    assert "_langfuse_trace" not in span.input
    assert span.input["retrieved_chunks"] == [
        {"chunk_id": "c1", "doc_name": "policy.pdf", "score": 0.9},
        {"chunk_id": "c2", "doc_name": "policy.pdf", "score": 0.9},
    ]
    assert span.start_metadata == {"retry_count": 1, "validation_retry_count": 0}

    assert span.output["graded_chunks"] == [{"chunk_id": "c1", "doc_name": "policy.pdf", "score": 0.9}]
    assert span.end_metadata["prompts_used"] == [{"agent": "grader", "version": "1.0"}]
    assert span.end_metadata["token_usage"] == {"input_tokens": 15, "output_tokens": 25, "calls": 1}
    assert span.end_metadata["latency_ms"] >= 0
    assert span.ended is True


def test_instrument_node_marks_error_on_exception() -> None:
    def node_fn(state: dict) -> dict:
        raise ValueError("boom")

    wrapped = instrument_node("grader", node_fn)
    trace = FakeTrace()

    with pytest.raises(ValueError):
        wrapped({"_langfuse_trace": trace})

    assert trace.spans[0].level == "ERROR"
    assert trace.spans[0].status_message == "boom"


def test_get_langfuse_client_disabled_by_default() -> None:
    tracing._client_initialized = False
    tracing._langfuse_client = None
    try:
        assert get_langfuse_client() is None
    finally:
        tracing._client_initialized = False
        tracing._langfuse_client = None


def test_start_trace_returns_none_when_disabled() -> None:
    assert start_trace(name="chat", session_id="s1") is None


def test_end_trace_is_noop_when_trace_is_none() -> None:
    end_trace(None, output={"a": 1})  # should not raise


def test_end_trace_updates_and_flushes() -> None:
    trace = FakeTrace()
    end_trace(trace, output={"answer": "hi"})
    assert trace.updated_output == {"answer": "hi"}
