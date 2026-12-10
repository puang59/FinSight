"""Sparse (BM25) retrieval."""

from __future__ import annotations

from finsight.index.bm25_store import BM25Store
from finsight.retrieval.types import Filters, ScoredChunk


class SparseRetriever:
    """BM25 search with pre-scoring metadata masks."""

    def __init__(self, store: BM25Store) -> None:
        self.store = store

    def search(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        """Top-k chunks by BM25 score."""
        return [
            ScoredChunk(chunk=p, score=s, source="bm25", rank=i)
            for i, (p, s) in enumerate(self.store.search(query, k, filters), start=1)
        ]
