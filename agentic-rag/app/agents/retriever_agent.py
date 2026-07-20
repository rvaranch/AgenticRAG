from collections.abc import Callable

from app.agents.state import GraphState
from app.retrieval.models import ScoredChunk
from app.retrieval.retriever import retrieve


def make_retriever_node(
    retrieve_fn: Callable[..., list[ScoredChunk]] = retrieve,
) -> Callable[[GraphState], dict]:
    def retriever_node(state: GraphState) -> dict:
        seen_ids: set[str] = set()
        aggregated: list[ScoredChunk] = []
        trace = state.get("_langfuse_trace")
        allowed_categories = state.get("allowed_categories")

        for sub_query in state["sub_queries"]:
            for scored in retrieve_fn(sub_query, trace=trace, allowed_categories=allowed_categories):
                if scored.chunk.chunk_id not in seen_ids:
                    seen_ids.add(scored.chunk.chunk_id)
                    aggregated.append(scored)

        return {"retrieved_chunks": aggregated}

    return retriever_node
