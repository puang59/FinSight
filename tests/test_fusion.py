import pytest

from finsight.retrieval.fusion import rrf
from finsight.retrieval.types import ScoredChunk


def sc(cid: str, score: float, source: str) -> ScoredChunk:
    return ScoredChunk(chunk={"chunk_id": cid, "text": cid}, score=score, source=source)


def test_rrf_matches_hand_computed_example() -> None:
    dense = [sc("a", 0.9, "dense"), sc("b", 0.8, "dense"), sc("c", 0.7, "dense")]
    bm25 = [sc("c", 12.0, "bm25"), sc("a", 9.0, "bm25"), sc("d", 3.0, "bm25")]
    fused = rrf([dense, bm25], k=60)
    scores = {f.chunk_id: f.score for f in fused}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert scores["d"] == pytest.approx(1 / 63)
    assert [f.chunk_id for f in fused] == ["a", "c", "b", "d"]
    assert fused[0].rank == 1 and fused[0].extra["dense_rank"] == 1.0


def test_rrf_weights() -> None:
    dense = [sc("a", 0.9, "dense"), sc("b", 0.8, "dense")]
    bm25 = [sc("b", 5.0, "bm25"), sc("a", 4.0, "bm25")]
    assert rrf([dense, bm25], k=60, weights=[1.0, 3.0])[0].chunk_id == "b"
    assert rrf([dense, bm25], k=60, weights=[3.0, 1.0])[0].chunk_id == "a"
    with pytest.raises(ValueError):
        rrf([dense, bm25], weights=[1.0])


def test_rrf_dedup_by_chunk_id() -> None:
    dense = [sc("a", 0.9, "dense"), sc("a", 0.5, "dense"), sc("b", 0.4, "dense")]
    fused = rrf([dense], k=60)
    assert [f.chunk_id for f in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(1 / 61)
