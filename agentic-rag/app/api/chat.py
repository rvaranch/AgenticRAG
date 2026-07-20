import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.agents.graph import get_default_graph, stream_graph
from app.api.dependencies import CurrentUser, get_current_user
from app.api.schemas import ChatRequest, ChatResponse, CitationOut, HistoryResponse, HistoryTurn
from app.memory.models import Turn, TurnCitation
from app.memory.session_store import SessionStore, get_default_session_store
from app.observability.tracing import end_trace, start_trace

router = APIRouter(tags=["chat"], dependencies=[Depends(get_current_user)])


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_chat_response(
    request: ChatRequest, session_store: SessionStore, current_user: CurrentUser
) -> AsyncIterator[str]:
    session_id = request.session_id or str(uuid.uuid4())

    trace = start_trace(
        name="chat_stream",
        session_id=session_id,
        doc_category=request.doc_category,
        input={"query": request.query},
    )

    initial_state = {
        "original_query": request.query,
        "session_id": session_id,
        "chat_history": [],
        "retry_count": 0,
        "validation_retry_count": 0,
        "allowed_categories": current_user.allowed_categories,
        "_langfuse_trace": trace,
    }

    try:
        async for event in stream_graph(initial_state):
            if event["type"] == "token":
                yield _sse_event("token", {"text": event["text"]})
                continue

            # event["type"] == "done"
            answer = event["answer"]
            citations = event["citations"]

            turn = Turn(
                query=request.query,
                answer=answer,
                citations=[TurnCitation(doc_name=c.doc_name, page_number=c.page_number) for c in citations],
            )
            session_store.append_turn(session_id, turn)
            end_trace(trace, output={"answer": answer, "turn_id": turn.turn_id})

            yield _sse_event(
                "done",
                {
                    "answer": answer,
                    "citations": [
                        {"doc_name": c.doc_name, "page_number": c.page_number} for c in citations
                    ],
                    "session_id": session_id,
                    "turn_id": turn.turn_id,
                },
            )
    except Exception as exc:
        end_trace(trace, output={"error": str(exc)})
        yield _sse_event("error", {"detail": f"Failed to generate an answer: {exc}"})


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    session_store: SessionStore = Depends(get_default_session_store),
    current_user: CurrentUser = Depends(get_current_user),
) -> ChatResponse | StreamingResponse:
    if request.stream:
        return StreamingResponse(
            _stream_chat_response(request, session_store, current_user), media_type="text/event-stream"
        )
    return _chat_sync(request, session_store, current_user)


def _chat_sync(request: ChatRequest, session_store: SessionStore, current_user: CurrentUser) -> ChatResponse:
    session_id = request.session_id or str(uuid.uuid4())

    trace = start_trace(
        name="chat",
        session_id=session_id,
        doc_category=request.doc_category,
        input={"query": request.query},
    )

    graph = get_default_graph()
    initial_state = {
        "original_query": request.query,
        "session_id": session_id,
        "chat_history": [],
        "retry_count": 0,
        "validation_retry_count": 0,
        "allowed_categories": current_user.allowed_categories,
        "_langfuse_trace": trace,
    }

    try:
        result = graph.invoke(initial_state)
    except Exception as exc:
        end_trace(trace, output={"error": str(exc)})
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, f"Failed to generate an answer: {exc}"
        ) from exc

    answer = result.get("generated_answer", "")
    citations = result.get("citations", [])

    turn = Turn(
        query=request.query,
        answer=answer,
        citations=[TurnCitation(doc_name=c.doc_name, page_number=c.page_number) for c in citations],
    )
    session_store.append_turn(session_id, turn)
    end_trace(trace, output={"answer": answer, "turn_id": turn.turn_id})

    return ChatResponse(
        answer=answer,
        citations=[CitationOut(doc_name=c.doc_name, page_number=c.page_number) for c in citations],
        session_id=session_id,
        turn_id=turn.turn_id,
    )


@router.get("/chat/{session_id}/history", response_model=HistoryResponse)
def get_history(
    session_id: str,
    session_store: SessionStore = Depends(get_default_session_store),
) -> HistoryResponse:
    turns = session_store.get_turns(session_id)
    summary = session_store.get_summary(session_id)

    if not turns and summary is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No session found for session_id '{session_id}'."
        )

    return HistoryResponse(
        session_id=session_id,
        summary=summary,
        turns=[
            HistoryTurn(
                turn_id=turn.turn_id,
                query=turn.query,
                answer=turn.answer,
                citations=[
                    CitationOut(doc_name=c.doc_name, page_number=c.page_number) for c in turn.citations
                ],
                timestamp=turn.timestamp,
            )
            for turn in turns
        ],
    )
