from app.agents.retriever_agent import make_retriever_node
from app.ingestion.models import Chunk
from app.retrieval.models import ScoredChunk


def _scored_chunk(chunk_id: str) -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_name="policy.pdf", chunk_index=0, chunk_text="text")
    return ScoredChunk(chunk=chunk, score=1.0, retrieval_method="hybrid")


def test_retriever_node_passes_allowed_categories_from_state() -> None:
    captured_calls = []

    def fake_retrieve(query: str, **kwargs):
        captured_calls.append(kwargs)
        return [_scored_chunk("c1")]

    node = make_retriever_node(fake_retrieve)
    state = {"sub_queries": ["q1"], "allowed_categories": ["HR", "Travel"]}

    node(state)

    assert captured_calls == [{"trace": None, "allowed_categories": ["HR", "Travel"]}]


def test_retriever_node_passes_none_when_state_has_no_allowed_categories() -> None:
    captured_calls = []

    def fake_retrieve(query: str, **kwargs):
        captured_calls.append(kwargs)
        return []

    node = make_retriever_node(fake_retrieve)
    state = {"sub_queries": ["q1"]}

    node(state)

    assert captured_calls == [{"trace": None, "allowed_categories": None}]


def test_retriever_node_deduplicates_across_sub_queries() -> None:
    def fake_retrieve(query: str, **kwargs):
        return [_scored_chunk("c1"), _scored_chunk("c2")]

    node = make_retriever_node(fake_retrieve)
    state = {"sub_queries": ["q1", "q2"], "allowed_categories": None}

    result = node(state)

    assert [c.chunk.chunk_id for c in result["retrieved_chunks"]] == ["c1", "c2"]
