"""Request/response schemas for the FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from finsight.retrieval.types import Filters

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class QueryRequest(BaseModel):
    """POST /query, /query/stream, /retrieve body."""

    question: str = Field(min_length=3, max_length=500)
    filters: Filters | None = None
    auto_filters: bool = False
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=10)
    debug: bool = False


class Citation(BaseModel):
    """One validated citation."""

    source_id: str
    doc_id: str
    title: str
    page: int
    snippet: str
    score: float


class Candidate(BaseModel):
    """A candidate chunk in one retrieval stage (debug view)."""

    chunk_id: str
    doc_id: str
    title: str
    page_start: int
    page_end: int
    chunk_type: str
    rank: int
    score: float
    dense_rank: float | None = None
    bm25_rank: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    preview: str = ""


class RetrievalDebug(BaseModel):
    """Candidates per stage with scores + latency + filters."""

    mode: str
    stages: dict[str, list[Candidate]]
    latency_ms: dict[str, float]
    filters_applied: dict[str, Any] | None = None
    suggested_filters: dict[str, Any] | None = None
    top_rerank_score: float | None = None


class QueryResponse(BaseModel):
    """POST /query response."""

    request_id: str
    answer: str
    abstained: bool
    citations: list[Citation]
    flags: list[str]
    warnings: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float]
    tokens: dict[str, int]
    est_cost_usd: float
    model: str
    prompt_version: str
    debug: RetrievalDebug | None = None


class RetrieveResponse(BaseModel):
    """POST /retrieve response (no LLM)."""

    request_id: str
    results: list[Candidate]
    debug: RetrievalDebug | None = None


class FeedbackRequest(BaseModel):
    """POST /feedback body."""

    request_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=1000)


class DocumentInfo(BaseModel):
    """GET /documents item."""

    doc_id: str
    title: str
    company: str
    doc_type: str
    fiscal_year: int | None
    n_pages: int
    n_chunks: int
    source_url: str
