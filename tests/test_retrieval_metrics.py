import math

import pytest

from finsight.eval.dataset import EvalRecord, Evidence, split
from finsight.eval.retrieval_metrics import (
    aggregate,
    evaluate_ranking,
    hit_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def c(doc: str, start: int, end: int | None = None) -> dict:
    return {"doc_id": doc, "page_start": start, "page_end": end or start}


GOLD = [Evidence(doc_id="a", page=5), Evidence(doc_id="b", page=2)]
RANKED = [c("x", 1), c("a", 4, 5), c("b", 9), c("b", 2)]


def test_hit_at_k_page_range() -> None:
    assert hit_at_k(RANKED, GOLD, 1) == 0.0
    assert hit_at_k(RANKED, GOLD, 2) == 1.0


def test_recall_at_k() -> None:
    assert recall_at_k(RANKED, GOLD, 2) == 0.5
    assert recall_at_k(RANKED, GOLD, 4) == 1.0
    assert recall_at_k(RANKED, [], 4) == 0.0


def test_mrr() -> None:
    assert reciprocal_rank(RANKED, GOLD) == 0.5
    assert reciprocal_rank([c("z", 1)], GOLD) == 0.0


def test_ndcg() -> None:
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, GOLD, 4) == pytest.approx(expected)
    assert ndcg_at_k([c("a", 5), c("b", 2)], GOLD, 2) == pytest.approx(1.0)


def test_evaluate_and_aggregate() -> None:
    m = evaluate_ranking(RANKED, GOLD, ks=(1, 5))
    assert set(m) == {"mrr", "hit@1", "recall@1", "ndcg@1", "hit@5", "recall@5", "ndcg@5"}
    agg = aggregate([m, {**m, "mrr": 1.0}])
    assert agg["mrr"] == pytest.approx(0.75)
    assert aggregate([]) == {}


def _rec(i: int, cat: str) -> EvalRecord:
    ans = cat != "unanswerable"
    return EvalRecord(
        qid=f"q{i:03d}",
        question="q",
        category=cat,
        gold_answer="a",
        gold_evidence=[Evidence(doc_id="a", page=1)] if ans else [],
        answerable=ans,
        source="human",
    )


def test_split_is_deterministic_and_stratified() -> None:
    recs = [_rec(i, "factual_text") for i in range(10)] + [
        _rec(i, "unanswerable") for i in range(10, 20)
    ]
    d1, t1 = split(recs)
    d2, t2 = split(recs)
    assert [r.qid for r in d1] == [r.qid for r in d2]
    assert len(d1) == 14 and len(t1) == 6
    assert sum(r.category == "unanswerable" for r in t1) == 3


def test_validation_rules() -> None:
    with pytest.raises(ValueError):
        EvalRecord(
            qid="x",
            question="q",
            category="factual_text",
            gold_answer="a",
            answerable=True,
            source="human",
        )
