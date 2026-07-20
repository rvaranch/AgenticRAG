from datetime import datetime

import chromadb

from app.core.config import settings
from app.ingestion.models import Chunk
from app.retrieval.embeddings import embed_texts

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.chroma_path)
    return _client


def get_collection() -> chromadb.Collection:
    return get_client().get_or_create_collection(settings.chroma_collection_name)


def _chunk_to_metadata(chunk: Chunk) -> dict:
    metadata: dict = {
        "doc_name": chunk.doc_name,
        "chunk_index": chunk.chunk_index,
        "section_heading": chunk.section_heading or "",
        "doc_category": chunk.doc_category or "",
        "effective_date": chunk.effective_date or "",
        "ingestion_timestamp": chunk.ingestion_timestamp.isoformat() if chunk.ingestion_timestamp else "",
    }
    if chunk.page_number is not None:
        metadata["page_number"] = chunk.page_number
    if chunk.page_range is not None:
        metadata["page_range_start"], metadata["page_range_end"] = chunk.page_range
    return metadata


def _metadata_to_chunk(chunk_id: str, document: str, metadata: dict) -> Chunk:
    page_range = None
    if "page_range_start" in metadata and "page_range_end" in metadata:
        page_range = (metadata["page_range_start"], metadata["page_range_end"])

    raw_timestamp = metadata.get("ingestion_timestamp")

    return Chunk(
        chunk_id=chunk_id,
        doc_name=metadata.get("doc_name", ""),
        chunk_index=metadata.get("chunk_index", 0),
        chunk_text=document,
        page_number=metadata.get("page_number"),
        page_range=page_range,
        section_heading=metadata.get("section_heading") or None,
        doc_category=metadata.get("doc_category") or None,
        effective_date=metadata.get("effective_date") or None,
        ingestion_timestamp=datetime.fromisoformat(raw_timestamp) if raw_timestamp else None,
    )


def add_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        return
    collection = get_collection()
    # Embed contextualized_text (situating sentence + chunk) when available, per
    # Anthropic's "contextual retrieval" technique; the raw chunk_text is still
    # what's stored/returned for citation and display.
    texts_to_embed = [chunk.contextualized_text or chunk.chunk_text for chunk in chunks]
    embeddings = embed_texts(texts_to_embed)
    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk.chunk_text for chunk in chunks],
        metadatas=[_chunk_to_metadata(chunk) for chunk in chunks],
    )


def _build_where(filters: dict | None) -> dict | None:
    if not filters:
        return None

    clauses = []
    if filters.get("doc_category"):
        clauses.append({"doc_category": {"$eq": filters["doc_category"]}})
    # `is not None` (not truthy) matters here: an empty list is a legitimate,
    # intentional "zero categories granted" RBAC filter (deny-all), not "unset".
    if filters.get("doc_category_in") is not None:
        clauses.append({"doc_category": {"$in": list(filters["doc_category_in"])}})
    if filters.get("effective_date_from"):
        clauses.append({"effective_date": {"$gte": filters["effective_date_from"]}})
    if filters.get("effective_date_to"):
        clauses.append({"effective_date": {"$lte": filters["effective_date_to"]}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def query_dense(query: str, top_k: int, filters: dict | None = None) -> list[tuple[Chunk, float]]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        where=_build_where(filters),
    )

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    scored: list[tuple[Chunk, float]] = []
    for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        chunk = _metadata_to_chunk(chunk_id, document, metadata)
        similarity = 1.0 / (1.0 + distance)
        scored.append((chunk, similarity))
    return scored


def list_documents() -> list[dict]:
    """Group indexed chunks by doc_name for a document-level registry view."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.get(include=["metadatas"])
    by_doc: dict[str, dict] = {}

    for metadata in result["metadatas"]:
        doc_name = metadata.get("doc_name", "")
        entry = by_doc.setdefault(
            doc_name,
            {
                "doc_name": doc_name,
                "doc_category": metadata.get("doc_category") or None,
                "chunk_count": 0,
                "ingestion_timestamp": None,
            },
        )
        entry["chunk_count"] += 1

        timestamp = metadata.get("ingestion_timestamp")
        if timestamp and (entry["ingestion_timestamp"] is None or timestamp < entry["ingestion_timestamp"]):
            entry["ingestion_timestamp"] = timestamp

    return sorted(by_doc.values(), key=lambda doc: doc["doc_name"])


def delete_document(doc_name: str) -> int:
    collection = get_collection()
    existing = collection.get(where={"doc_name": {"$eq": doc_name}}, include=[])
    ids = existing["ids"]
    if not ids:
        return 0
    collection.delete(ids=ids)
    return len(ids)
