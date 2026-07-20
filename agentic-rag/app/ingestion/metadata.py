from datetime import datetime, timezone

from app.ingestion.models import Chunk


def enrich_metadata(chunk: Chunk, doc_category: str, effective_date: str | None) -> Chunk:
    return chunk.model_copy(
        update={
            "doc_category": doc_category,
            "effective_date": effective_date,
            "ingestion_timestamp": datetime.now(timezone.utc),
        }
    )
