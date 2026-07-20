from app.ingestion.models import Chunk
from app.retrieval import vector_store


class FakeCollection:
    def __init__(self) -> None:
        self.upserted: dict | None = None

    def upsert(self, ids, embeddings, documents, metadatas) -> None:
        self.upserted = {"ids": ids, "embeddings": embeddings, "documents": documents, "metadatas": metadatas}


def test_add_chunks_embeds_contextualized_text_when_present(monkeypatch) -> None:
    fake_collection = FakeCollection()
    embedded_texts: list[list[str]] = []

    monkeypatch.setattr(vector_store, "get_collection", lambda: fake_collection)
    monkeypatch.setattr(
        vector_store,
        "embed_texts",
        lambda texts: embedded_texts.append(texts) or [[0.0] for _ in texts],
    )

    chunk_with_context = Chunk(
        chunk_id="c1",
        doc_name="policy.pdf",
        chunk_index=0,
        chunk_text="raw text",
        contextualized_text="situating sentence. raw text",
    )
    chunk_without_context = Chunk(chunk_id="c2", doc_name="policy.pdf", chunk_index=1, chunk_text="other raw text")

    vector_store.add_chunks([chunk_with_context, chunk_without_context])

    assert embedded_texts == [["situating sentence. raw text", "other raw text"]]
    # the raw text is still what's stored as the retrievable/citable document
    assert fake_collection.upserted["documents"] == ["raw text", "other raw text"]


def test_add_chunks_noop_on_empty_list(monkeypatch) -> None:
    called = False

    def fail(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(vector_store, "get_collection", fail)

    vector_store.add_chunks([])

    assert called is False


# ---- _build_where: doc_category_in (RBAC) ----


def test_build_where_none_when_no_filters() -> None:
    assert vector_store._build_where(None) is None
    assert vector_store._build_where({}) is None


def test_build_where_doc_category_in() -> None:
    where = vector_store._build_where({"doc_category_in": ["HR", "Travel"]})
    assert where == {"doc_category": {"$in": ["HR", "Travel"]}}


def test_build_where_empty_doc_category_in_still_builds_a_clause() -> None:
    # An empty list is a deliberate "deny all" RBAC filter, not "no filter" —
    # `is not None` (not truthiness) must be what gates building this clause.
    where = vector_store._build_where({"doc_category_in": []})
    assert where == {"doc_category": {"$in": []}}


def test_build_where_combines_doc_category_and_doc_category_in() -> None:
    where = vector_store._build_where({"doc_category": "Compliance", "doc_category_in": ["HR", "Travel"]})
    assert where == {
        "$and": [
            {"doc_category": {"$eq": "Compliance"}},
            {"doc_category": {"$in": ["HR", "Travel"]}},
        ]
    }
