"""Cross-encoder reranking."""

from __future__ import annotations

import logging
import math
import time
from functools import lru_cache

from finsight.config import RerankerConfig
from finsight.retrieval.types import ScoredChunk

log = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Numerically safe logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@lru_cache(maxsize=2)
def _load(model: str, max_length: int, device: str):  # noqa: ANN202
    import torch
    from sentence_transformers import CrossEncoder

    log.info("loading reranker %s on %s", model, device)
    return CrossEncoder(
        model, max_length=max_length, device=device, activation_fn=torch.nn.Identity()
    )


@lru_cache(maxsize=2)
def _load_onnx(model: str):  # noqa: ANN202
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    log.info("loading ONNX reranker %s (fastembed)", model)
    return TextCrossEncoder(model)


class Reranker:
    """Scores (query, chunk.text) pairs; returns raw logits + sigmoid-normalized scores."""

    def __init__(self, cfg: RerankerConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = device

    @property
    def model(self):  # noqa: ANN201
        return _load(self.cfg.model, self.cfg.max_length, self.device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Raw relevance logits."""
        if not texts:
            return []
        if self.cfg.backend == "onnx":
            enc = _load_onnx(self.cfg.model)
            return [float(x) for x in enc.rerank(query, texts, batch_size=self.cfg.batch_size)]
        out = self.model.predict(
            [(query, t) for t in texts], batch_size=self.cfg.batch_size, show_progress_bar=False
        )
        return [float(x) for x in out]

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        """Re-order candidates by cross-encoder score and keep top_k."""
        t = time.perf_counter()
        raw = self.score(query, [c.chunk["text"] for c in candidates])
        scored = []
        for c, r in zip(candidates, raw, strict=True):
            extra = {**c.extra, "rrf_score": c.score, "rerank_raw": r, "rerank_sigmoid": sigmoid(r)}
            scored.append(
                ScoredChunk(chunk=c.chunk, score=sigmoid(r), source="rerank", extra=extra)
            )
        scored.sort(key=lambda s: (-s.extra["rerank_raw"], s.chunk_id))
        for i, s in enumerate(scored, start=1):
            s.rank = i
        log.debug(
            "reranked %d candidates in %.0f ms", len(candidates), (time.perf_counter() - t) * 1e3
        )
        return scored[:top_k]
