import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.ingestion.models import Chunk


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class BM25Index:
    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        # Index contextualized_text when available (Anthropic "contextual retrieval"
        # applies the situating sentence to both the embedding and the BM25 index).
        tokenized = [_tokenize(chunk.contextualized_text or chunk.chunk_text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def query(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]

    def remove_document(self, doc_name: str) -> int:
        remaining = [chunk for chunk in self._chunks if chunk.doc_name != doc_name]
        removed = len(self._chunks) - len(remaining)
        if removed:
            self.build(remaining)
        return removed

    def save(self, path: str | None = None) -> None:
        target = Path(path or settings.bm25_index_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(self._chunks, f)

    def load(self, path: str | None = None) -> None:
        target = Path(path or settings.bm25_index_path)
        with target.open("rb") as f:
            chunks = pickle.load(f)
        self.build(chunks)


_index: BM25Index | None = None


def get_bm25_index() -> BM25Index:
    global _index
    if _index is None:
        _index = BM25Index()
        path = Path(settings.bm25_index_path)
        if path.exists():
            _index.load(str(path))
    return _index
