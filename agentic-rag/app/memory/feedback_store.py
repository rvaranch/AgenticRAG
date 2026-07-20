import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class Feedback(BaseModel):
    feedback_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    turn_id: str
    rating: int
    comment: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FeedbackStore(ABC):
    """Abstract feedback sink, kept swappable the same way SessionStore is."""

    @abstractmethod
    def add_feedback(self, feedback: Feedback) -> None: ...

    @abstractmethod
    def list_feedback(self, session_id: str | None = None) -> list[Feedback]:
        """Return stored feedback, optionally filtered to one session (for eval reporting)."""


class InMemoryFeedbackStore(FeedbackStore):
    def __init__(self) -> None:
        self._feedback: list[Feedback] = []

    def add_feedback(self, feedback: Feedback) -> None:
        self._feedback.append(feedback)

    def list_feedback(self, session_id: str | None = None) -> list[Feedback]:
        if session_id is None:
            return list(self._feedback)
        return [item for item in self._feedback if item.session_id == session_id]


_default_store: FeedbackStore | None = None


def get_default_feedback_store() -> FeedbackStore:
    global _default_store
    if _default_store is None:
        _default_store = InMemoryFeedbackStore()
    return _default_store
