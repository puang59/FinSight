"""QUALITY GATE: hybrid_rerank must find the gold page in the top-5 for >= 80% of fixture Qs."""

import json

import pytest

from finsight.eval.dataset import Evidence
from finsight.eval.retrieval_metrics import aggregate, evaluate_ranking
from tests.conftest import FIXTURES

pytestmark = pytest.mark.slow


def test_fixture_hit_at_5(fixture_retriever) -> None:
    rows = []
    for line in (FIXTURES / "questions.jsonl").open():
        q = json.loads(line)
        gold = [Evidence(**e) for e in q["gold_evidence"]]
        res = fixture_retriever.search(q["question"], mode="hybrid_rerank", k=5)
        rows.append(evaluate_ranking([r.chunk for r in res.results], gold, ks=(1, 5)))
    agg = aggregate(rows)
    print(f"fixture quality gate: hit@1={agg['hit@1']:.2f} hit@5={agg['hit@5']:.2f}")
    assert len(rows) == 10
    assert agg["hit@5"] >= 0.8
