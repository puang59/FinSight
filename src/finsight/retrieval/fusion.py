"""Reciprocal Rank Fusion."""

from __future__ import annotations

from finsight.retrieval.types import ScoredChunk


def rrf(
    result_lists: list[list[ScoredChunk]], k: int = 60, weights: list[float] | None = None
) -> list[ScoredChunk]:
    """score(d) = sum_i w_i / (k + rank_i(d)), 1-based ranks; keeps best metadata per chunk_id."""
    weights = weights or [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must match result_lists")
    scores: dict[str, float] = {}
    best: dict[str, ScoredChunk] = {}
    ranks: dict[str, dict[str, float]] = {}
    for w, results in zip(weights, result_lists, strict=True):
        seen: set[str] = set()
        for rank, sc in enumerate(results, start=1):
            cid = sc.chunk_id
            if cid in seen:  # duplicates inside one list count once (best rank)
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            ranks.setdefault(cid, {})[f"{sc.source}_rank"] = float(rank)
            ranks[cid][f"{sc.source}_score"] = sc.score
            if cid not in best or sc.score > best[cid].score:
                best[cid] = sc
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [
        ScoredChunk(chunk=best[cid].chunk, score=s, source="rrf", rank=i, extra=ranks[cid])
        for i, (cid, s) in enumerate(fused, start=1)
    ]
