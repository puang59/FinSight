"""Retrieval metrics: Hit@k, Recall@k, MRR, nDCG@k with page-range matching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from finsight.eval.dataset import Evidence


def is_hit(chunk: dict[str, Any], ev: Evidence) -> bool:
    """chunk.doc_id == gold.doc_id and page_start <= gold.page <= page_end."""
    return chunk["doc_id"] == ev.doc_id and chunk["page_start"] <= ev.page <= chunk["page_end"]


def relevant(chunk: dict[str, Any], gold: Sequence[Evidence]) -> bool:
    """True if the chunk covers any gold evidence page."""
    return any(is_hit(chunk, ev) for ev in gold)


def hit_at_k(ranked: Sequence[dict[str, Any]], gold: Sequence[Evidence], k: int) -> float:
    """1.0 if any of the top-k chunks covers a gold page."""
    return float(any(relevant(c, gold) for c in ranked[:k]))


def recall_at_k(ranked: Sequence[dict[str, Any]], gold: Sequence[Evidence], k: int) -> float:
    """Fraction of gold evidence pages covered by the top-k chunks."""
    if not gold:
        return 0.0
    found = sum(1 for ev in gold if any(is_hit(c, ev) for c in ranked[:k]))
    return found / len(gold)


def reciprocal_rank(ranked: Sequence[dict[str, Any]], gold: Sequence[Evidence]) -> float:
    """1/rank of the first relevant chunk (0 if none)."""
    for i, c in enumerate(ranked, start=1):
        if relevant(c, gold):
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[dict[str, Any]], gold: Sequence[Evidence], k: int) -> float:
    """Binary-relevance nDCG@k; each gold page can be credited once."""
    credited: set[tuple[str, int]] = set()
    dcg = 0.0
    for i, c in enumerate(ranked[:k], start=1):
        new = [ev for ev in gold if is_hit(c, ev) and (ev.doc_id, ev.page) not in credited]
        if new:
            credited.add((new[0].doc_id, new[0].page))
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_ranking(
    ranked: Sequence[dict[str, Any]], gold: Sequence[Evidence], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    """All metrics for one query."""
    out = {"mrr": reciprocal_rank(ranked, gold)}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(ranked, gold, k)
        out[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, gold, k)
    return out


def aggregate(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric across queries."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}
