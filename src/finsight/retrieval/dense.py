"""Dense retrieval over Qdrant."""

from __future__ import annotations

from finsight.index.embedder import Embedder
from finsight.index.vector_store import VectorStore
from finsight.retrieval.types import Filters, ScoredChunk


class DenseRetriever:
    """Embeds the query (with prefix) and searches the vector store."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def search(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        """Top-k chunks by cosine similarity."""
        hits = self.store.search(self.embedder.embed_query(query), k, filters)
        return [
            ScoredChunk(chunk=p, score=s, source="dense", rank=i)
            for i, (p, s) in enumerate(hits, start=1)
        ]
