from pydantic import BaseModel


class ChunkJudgment(BaseModel):
    chunk_id: str
    justification: str


class LLMRerankResult(BaseModel):
    ranked: list[ChunkJudgment]
