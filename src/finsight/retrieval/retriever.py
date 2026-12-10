"""One entry point for all retrieval modes: dense, bm25, hybrid, hybrid_rerank."""

from __future__ import annotations

import logging
import time
from typing import Literal

from pydantic import BaseModel, Field

from finsight.config import AppConfig
from finsight.index.bm25_store import BM25Store
from finsight.index.build import bm25_path
from finsight.index.embedder import Embedder
from finsight.index.vector_store import VectorStore
from finsight.retrieval.dense import DenseRetriever
from finsight.retrieval.filters import merge_filters, suggest_filters
from finsight.retrieval.fusion import rrf
from finsight.retrieval.rerank import Reranker
from finsight.retrieval.sparse import SparseRetriever
from finsight.retrieval.types import Filters, ScoredChunk
from finsight.utils.timing import timed

log = logging.getLogger(__name__)

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
MODES: tuple[str, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


class RetrievalResult(BaseModel):
    """Final ranked chunks + debug info (candidates per stage, per-stage latency)."""

    query: str
    mode: str
    results: list[ScoredChunk]
    candidates: dict[str, list[ScoredChunk]] = Field(default_factory=dict)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    filters: Filters | None = None
    suggested_filters: Filters | None = None

    @property
    def top_rerank_score(self) -> float | None:
        """Best sigmoid reranker score (None if the reranker did not run)."""
        vals = [r.extra.get("rerank_sigmoid") for r in self.results]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None


class Retriever:
    """Hybrid retriever over one chunking strategy's indexes."""

    def __init__(
        self,
        cfg: AppConfig,
        strategy: str | None = None,
        embed_model: str | None = None,
        bm25: BM25Store | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.cfg = cfg
        self.strategy = strategy or cfg.retrieval.default_strategy
        emb_cfg = cfg.retrieval.embedder.model_copy(
            update={"model": embed_model} if embed_model else {}
        )
        self.embedder = Embedder(emb_cfg)
        self.vstore = VectorStore(cfg, self.strategy, emb_cfg.model)
        self.bm25 = bm25 or BM25Store.load(bm25_path(cfg, self.strategy))
        self.dense = DenseRetriever(self.embedder, self.vstore)
        self.sparse = SparseRetriever(self.bm25)
        self.reranker = reranker or Reranker(cfg.retrieval.reranker, emb_cfg.device)

    def warmup(self) -> None:
        """Load models once (one dummy encode + one rerank)."""
        self.embedder.embed_query("warmup")
        self.reranker.score("warmup", ["warmup"])

    def search(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        filters: Filters | None = None,
        k: int | None = None,
        auto_filters: bool = False,
        k_candidates: int | None = None,
        rerank_top_n: int | None = None,
    ) -> RetrievalResult:
        """Retrieve top-k chunks for a query."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        rc = self.cfg.retrieval
        k = k or rc.top_k_final
        kc = k_candidates or rc.k_candidates
        top_n = rerank_top_n or rc.rerank_top_n
        lat: dict[str, float] = {}
        t0 = time.perf_counter()
        suggested = suggest_filters(query, self.cfg.corpus)
        active = merge_filters(filters, suggested) if auto_filters else filters
        cands: dict[str, list[ScoredChunk]] = {}

        if mode in ("dense", "hybrid", "hybrid_rerank"):
            with timed(lat, "dense"):
                cands["dense"] = self.dense.search(query, kc, active)
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            with timed(lat, "bm25"):
                cands["bm25"] = self.sparse.search(query, kc, active)

        if mode == "dense":
            results = cands["dense"][:k]
        elif mode == "bm25":
            results = cands["bm25"][:k]
        else:
            with timed(lat, "fusion"):
                fused = rrf([cands["dense"], cands["bm25"]], rc.fusion.rrf_k, rc.fusion.weights)
            cands["fused"] = fused
            if mode == "hybrid":
                results = fused[:k]
            else:
                with timed(lat, "rerank"):
                    reranked = self.reranker.rerank(query, fused[:top_n], top_n)
                if rc.reranker.fusion == "rrf":
                    # cross-encoder order as a third vote, so it cannot single-handedly
                    # override strong lexical/dense agreement
                    by_id = {r.chunk_id: r.extra for r in reranked}
                    three = rrf([cands["dense"], cands["bm25"], reranked], rc.fusion.rrf_k)
                    results = []
                    for r in [x for x in three if x.chunk_id in by_id][:k]:
                        ex = by_id[r.chunk_id]
                        r.extra.update({k2: ex[k2] for k2 in ("rerank_raw", "rerank_sigmoid")})
                        results.append(r)
                else:
                    results = reranked[:k]
                cands["rerank"] = reranked
        lat["total"] = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            query=query,
            mode=mode,
            results=results,
            candidates=cands,
            latency_ms=lat,
            filters=active,
            suggested_filters=suggested,
        )
