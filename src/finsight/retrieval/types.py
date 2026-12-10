"""Shared retrieval data types."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Filters(BaseModel):
    """Optional metadata filters; empty fields are ignored."""

    company: list[str] | None = None
    fiscal_year: list[int] | None = None
    doc_type: list[str] | None = None
    doc_ids: list[str] | None = None

    def is_empty(self) -> bool:
        """True if no field is set."""
        return not any([self.company, self.fiscal_year, self.doc_type, self.doc_ids])

    def matches(self, payload: dict[str, Any]) -> bool:
        """Python-side check used by BM25 and tests."""
        checks = [
            (self.company, payload.get("company")),
            (self.fiscal_year, payload.get("fiscal_year")),
            (self.doc_type, payload.get("doc_type")),
            (self.doc_ids, payload.get("doc_id")),
        ]
        return all(not allowed or value in allowed for allowed, value in checks)


class ScoredChunk(BaseModel):
    """A chunk payload with a score from one retrieval stage."""

    chunk: dict[str, Any]
    score: float
    source: str
    rank: int = 0
    extra: dict[str, float] = Field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return str(self.chunk["chunk_id"])
