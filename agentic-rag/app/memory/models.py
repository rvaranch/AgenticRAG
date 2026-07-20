import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class TurnCitation(BaseModel):
    doc_name: str
    page_number: int | None = None


class Turn(BaseModel):
    turn_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    answer: str
    citations: list[TurnCitation] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
