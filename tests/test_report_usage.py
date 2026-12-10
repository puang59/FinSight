from scripts.report_usage import build_report


def test_build_report() -> None:
    queries = [
        {
            "ts": "2026-12-10T10:00:00",
            "endpoint": "/query",
            "question_hash": "a",
            "abstained": True,
            "flags": ["low_retrieval_confidence"],
            "latency_ms": {"total": 100.0},
            "top_score": 0.01,
        },
        {
            "ts": "2026-12-10T11:00:00",
            "endpoint": "/query",
            "question_hash": "b",
            "abstained": False,
            "flags": [],
            "latency_ms": {"total": 300.0},
            "top_score": 0.9,
        },
        {"ts": "2026-12-11T09:00:00", "endpoint": "/retrieve", "question_hash": "c"},
    ]
    rep = build_report(queries, [{"rating": "up"}, {"rating": "down"}, {"rating": "up"}])
    assert rep["n_queries"] == 3 and rep["n_answers"] == 2
    assert rep["abstention_rate"] == 0.5
    assert rep["queries_per_day"] == {"2026-12-10": 2, "2026-12-11": 1}
    assert rep["feedback"]["up_ratio"] == 0.667
    assert rep["low_confidence_retrievals"] == 1
