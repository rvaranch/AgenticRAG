from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_current_user
from app.api.schemas import FeedbackRequest, FeedbackResponse
from app.memory.feedback_store import Feedback, FeedbackStore, get_default_feedback_store
from app.memory.session_store import SessionStore, get_default_session_store

router = APIRouter(tags=["feedback"], dependencies=[Depends(get_current_user)])


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def submit_feedback(
    request: FeedbackRequest,
    feedback_store: FeedbackStore = Depends(get_default_feedback_store),
    session_store: SessionStore = Depends(get_default_session_store),
) -> FeedbackResponse:
    # Only the session's existence is verified, not the specific turn_id: turns older
    # than the rolling window may already have been condensed into the summary and
    # dropped (see history_summarizer), so a valid turn_id could legitimately no
    # longer be present in get_turns().
    turns = session_store.get_turns(request.session_id)
    summary = session_store.get_summary(request.session_id)
    if not turns and summary is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"No session found for session_id '{request.session_id}'."
        )

    feedback = Feedback(
        session_id=request.session_id,
        turn_id=request.turn_id,
        rating=request.rating,
        comment=request.comment,
    )
    feedback_store.add_feedback(feedback)

    return FeedbackResponse(
        feedback_id=feedback.feedback_id, session_id=feedback.session_id, turn_id=feedback.turn_id
    )
