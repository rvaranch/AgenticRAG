import logging
import time
from collections.abc import Callable
from typing import Any

from app.agents.state import GraphState
from app.core.config import settings
from app.core.llm_client import get_usage_accumulator, reset_usage_accumulator
from app.prompts.loader import get_prompt_usage_log, reset_prompt_usage_log

logger = logging.getLogger(__name__)

_langfuse_client: Any | None = None
_client_initialized = False


def get_langfuse_client() -> Any | None:
    """Return a configured Langfuse client, or None if tracing isn't configured.

    Self-hosted via docker-compose (see the `langfuse` + `langfuse-db` services);
    LANGFUSE_HOST defaults to that local deployment rather than Langfuse Cloud.
    """
    global _langfuse_client, _client_initialized
    if _client_initialized:
        return _langfuse_client

    _client_initialized = True
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.info("Langfuse keys not configured; tracing is disabled.")
        return None

    try:
        from langfuse import Langfuse

        _langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception:
        logger.warning("Could not initialize Langfuse client; tracing is disabled.", exc_info=True)
        _langfuse_client = None

    return _langfuse_client


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value


def _safe_state_snapshot(state: dict) -> dict:
    """Serialize graph state for a trace: chunk lists collapse to id/doc/score only."""
    snapshot: dict[str, Any] = {}
    for key, value in state.items():
        if key.startswith("_"):
            continue
        if key in {"retrieved_chunks", "graded_chunks"}:
            snapshot[key] = [
                {"chunk_id": sc.chunk.chunk_id, "doc_name": sc.chunk.doc_name, "score": sc.score}
                for sc in value
            ]
        elif key == "citations":
            snapshot[key] = [_jsonable(c) for c in value]
        elif key == "validation_result":
            snapshot[key] = _jsonable(value)
        else:
            snapshot[key] = value
    return snapshot


def start_trace(
    name: str,
    session_id: str | None,
    doc_category: str | None = None,
    input: dict | None = None,
) -> Any | None:
    """Start a per-request trace. Returns None (a safe no-op downstream) if tracing is disabled."""
    client = get_langfuse_client()
    if client is None:
        return None

    tags = [doc_category] if doc_category else []
    return client.trace(name=name, session_id=session_id, tags=tags, input=input)


def end_trace(trace: Any | None, output: dict | None = None) -> None:
    if trace is None:
        return
    trace.update(output=output)
    client = get_langfuse_client()
    if client is not None:
        # Request/response lifecycle is short-lived, so flush synchronously
        # rather than relying on the SDK's background batching to catch up.
        client.flush()


def instrument_node(agent_name: str, node_fn: Callable[[GraphState], dict]) -> Callable[[GraphState], dict]:
    """Wrap a LangGraph node so its execution becomes a child span of the
    request's Langfuse trace (threaded through state["_langfuse_trace"]),
    capturing input/output state, prompt version(s) used, latency, token
    usage, and retry/loop metadata. A no-op when tracing is disabled."""

    def wrapped(state: GraphState) -> dict:
        trace = state.get("_langfuse_trace")

        if trace is None:
            return node_fn(state)

        reset_usage_accumulator()
        reset_prompt_usage_log()
        start = time.perf_counter()

        span = trace.span(
            name=agent_name,
            input=_safe_state_snapshot(state),
            metadata={
                "retry_count": state.get("retry_count", 0),
                "validation_retry_count": state.get("validation_retry_count", 0),
            },
        )

        try:
            result = node_fn(state)
        except Exception as exc:
            span.end(level="ERROR", status_message=str(exc))
            raise

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        span.end(
            output=_safe_state_snapshot(result),
            metadata={
                "latency_ms": latency_ms,
                "prompts_used": get_prompt_usage_log(),
                "token_usage": get_usage_accumulator(),
            },
        )
        return result

    return wrapped


def log_eval_run_to_langfuse(results: list, run_name: str, dataset_name: str = "agentic-rag-eval") -> bool:
    """Best-effort: log an evaluation run as a Langfuse dataset run, if the
    installed Langfuse SDK version exposes the dataset/scoring APIs this needs.
    Returns whether anything was logged; never raises — a standalone markdown
    report is the source of truth regardless of what this does.
    """
    client = get_langfuse_client()
    if client is None or not hasattr(client, "trace") or not hasattr(client, "score"):
        return False

    try:
        if hasattr(client, "create_dataset"):
            try:
                client.create_dataset(name=dataset_name)
            except Exception:
                pass  # already exists

        for result in results:
            trace = client.trace(
                name="eval-question",
                input={"question": result.question},
                output={"answer": result.generated_answer},
                tags=[result.category, "eval", run_name],
                metadata={"run_name": run_name, "ground_truth": result.ground_truth},
            )
            for metric_name, value in result.scores.items():
                client.score(trace_id=trace.id, name=metric_name, value=value)

            if hasattr(client, "create_dataset_item"):
                try:
                    item = client.create_dataset_item(
                        dataset_name=dataset_name,
                        input={"question": result.question},
                        expected_output={"answer": result.ground_truth},
                    )
                    if hasattr(item, "link"):
                        item.link(trace, run_name=run_name)
                except Exception:
                    logger.debug("Could not link eval result to a Langfuse dataset item", exc_info=True)

        client.flush()
        logger.info("Logged %d evaluation result(s) to Langfuse (run=%s)", len(results), run_name)
        return True
    except Exception:
        logger.warning("Langfuse eval-run logging failed; the markdown report is still authoritative", exc_info=True)
        return False
