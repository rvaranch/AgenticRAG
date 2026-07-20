from collections.abc import AsyncIterator, Callable

from langgraph.graph import END, StateGraph

from app.agents.generator_agent import extract_citations, make_generator_node, stream_generator
from app.agents.grader_agent import make_grader_node, make_query_rewrite_node
from app.agents.retriever_agent import make_retriever_node
from app.agents.router_agent import make_router_node
from app.agents.state import GraphState
from app.agents.validator_agent import make_validator_node
from app.core.config import settings
from app.core.llm_client import LLMClient, get_default_llm_client
from app.memory.session_store import SessionStore, get_default_session_store
from app.observability.tracing import instrument_node
from app.prompts.loader import PromptRegistry, get_default_registry
from app.retrieval.models import ScoredChunk
from app.retrieval.retriever import retrieve


def route_after_router(state: GraphState) -> str:
    return "retriever" if state.get("sub_queries") else "end"


def route_after_grading(state: GraphState) -> str:
    below_threshold = state.get("relevance_score", 0.0) < settings.relevance_threshold
    retries_left = state.get("retry_count", 0) < settings.max_grader_retries
    return "rewrite" if (below_threshold and retries_left) else "generate"


def route_after_validation(state: GraphState) -> str:
    return "regenerate" if state.get("validator_feedback") else "end"


def build_agentic_rag_graph(
    llm_client: LLMClient | None = None,
    retrieve_fn: Callable[[str], list[ScoredChunk]] | None = None,
    session_store: SessionStore | None = None,
    prompt_registry: PromptRegistry | None = None,
):
    llm_client = llm_client or get_default_llm_client()
    retrieve_fn = retrieve_fn or retrieve
    session_store = session_store or get_default_session_store()
    prompt_registry = prompt_registry or get_default_registry()

    graph = StateGraph(GraphState)

    graph.add_node("router", instrument_node("router", make_router_node(llm_client, session_store, prompt_registry)))
    graph.add_node("retriever", instrument_node("retriever", make_retriever_node(retrieve_fn)))
    graph.add_node("grader", instrument_node("grader", make_grader_node(llm_client, prompt_registry)))
    graph.add_node("rewrite", instrument_node("rewrite", make_query_rewrite_node(llm_client, prompt_registry)))
    graph.add_node("generator", instrument_node("generator", make_generator_node(llm_client, prompt_registry)))
    graph.add_node("validator", instrument_node("validator", make_validator_node(llm_client, prompt_registry)))

    graph.set_entry_point("router")

    graph.add_conditional_edges("router", route_after_router, {"retriever": "retriever", "end": END})
    graph.add_edge("retriever", "grader")
    graph.add_conditional_edges(
        "grader", route_after_grading, {"rewrite": "rewrite", "generate": "generator"}
    )
    graph.add_edge("rewrite", "retriever")
    graph.add_edge("generator", "validator")
    graph.add_conditional_edges(
        "validator", route_after_validation, {"regenerate": "generator", "end": END}
    )

    return graph.compile()


_default_graph = None


def get_default_graph():
    global _default_graph
    if _default_graph is None:
        _default_graph = build_agentic_rag_graph()
    return _default_graph


async def stream_graph(
    initial_state: GraphState,
    llm_client: LLMClient | None = None,
    retrieve_fn: Callable[..., list[ScoredChunk]] | None = None,
    session_store: SessionStore | None = None,
    prompt_registry: PromptRegistry | None = None,
) -> AsyncIterator[dict]:
    """Streaming counterpart to build_agentic_rag_graph()/get_default_graph().

    router -> retriever -> grader (with its rewrite retry loop) run
    synchronously to completion exactly as in the compiled graph, since they
    need full outputs to make routing decisions. Once ready to answer, the
    generator streams token-by-token; citations depend on the complete answer
    so they're computed after the stream ends and emitted as a single final
    event, never interleaved with tokens.

    The validator still runs once afterward (for faithfulness logging/
    tracing), but — unlike the compiled graph — a failed check does not loop
    back to regenerate here: tokens already sent to the client can't be
    un-sent, so streaming mode trades that retry guarantee for the ability to
    stream at all. validation_result is included in the final event so a
    caller can surface it if they want to.

    Yields {"type": "token", "text": ...} while streaming, then exactly one
    {"type": "done", "answer": ..., "citations": [...], "validation_result": ...}.
    """
    llm_client = llm_client or get_default_llm_client()
    retrieve_fn = retrieve_fn or retrieve
    session_store = session_store or get_default_session_store()
    prompt_registry = prompt_registry or get_default_registry()

    router_node = instrument_node("router", make_router_node(llm_client, session_store, prompt_registry))
    retriever_node = instrument_node("retriever", make_retriever_node(retrieve_fn))
    grader_node = instrument_node("grader", make_grader_node(llm_client, prompt_registry))
    rewrite_node = instrument_node("rewrite", make_query_rewrite_node(llm_client, prompt_registry))
    validator_node = instrument_node("validator", make_validator_node(llm_client, prompt_registry))

    state: dict = dict(initial_state)
    state.update(router_node(state))

    if not state.get("sub_queries"):
        yield {
            "type": "done",
            "answer": state.get("generated_answer", ""),
            "citations": state.get("citations", []),
            "validation_result": None,
        }
        return

    state.update(retriever_node(state))
    state.update(grader_node(state))

    while (
        state.get("relevance_score", 0.0) < settings.relevance_threshold
        and state.get("retry_count", 0) < settings.max_grader_retries
    ):
        state.update(rewrite_node(state))
        state.update(retriever_node(state))
        state.update(grader_node(state))

    answer_parts: list[str] = []
    async for token in stream_generator(llm_client, state, prompt_registry):
        answer_parts.append(token)
        yield {"type": "token", "text": token}

    full_answer = "".join(answer_parts)
    state["generated_answer"] = full_answer
    state["citations"] = extract_citations(llm_client, state, full_answer, prompt_registry)

    validation_update = validator_node(state)

    yield {
        "type": "done",
        "answer": full_answer,
        "citations": state["citations"],
        "validation_result": validation_update.get("validation_result"),
    }
