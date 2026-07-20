from pydantic import BaseModel

from app.ingestion.models import Chunk


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    retrieval_method: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
