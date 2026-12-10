import json

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def client(fixture_cfg, fixture_index, tmp_path_factory):
    from finsight.api.deps import build_state
    from finsight.api.main import create_app

    app = create_app()
    state = build_state(fixture_cfg, warmup=False)
    state.limiter.per_minute = 1000
    app.state.fs = state
    with TestClient(app) as c:
        yield c


def test_health_ready_documents(client) -> None:
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/ready").json()
    assert r["ready"] and r["llm_available"] and r["llm_provider"] == "fake"
    docs = client.get("/documents").json()
    assert {d["doc_id"] for d in docs} == {"acme_ar_fy2024", "fixture_gold_circ"}
    assert all(d["n_pages"] > 0 and d["n_chunks"] > 0 for d in docs)


def test_query_returns_schema_with_citations(client) -> None:
    r = client.post(
        "/query", json={"question": "What was the gross NPA ratio in fiscal 2024?", "debug": True}
    )
    assert r.status_code == 200
    body = r.json()
    assert r.headers["X-Request-ID"] == body["request_id"]
    if not body["abstained"]:
        assert body["citations"] and body["citations"][0]["page"] >= 1
        assert "[S1]" in body["answer"]
    assert body["prompt_version"].startswith("answer-v")
    assert set(body["latency_ms"]) >= {"retrieve", "rerank", "total"}
    lat = body["latency_ms"]
    assert lat["total"] >= lat["rerank"] + lat["retrieve"] - 1.0
    assert "rerank" in body["debug"]["stages"]


def test_question_length_validation(client) -> None:
    assert client.post("/query", json={"question": "LTV"}).status_code in (200, 503)
    assert client.post("/query", json={"question": "x" * 600}).status_code == 422
    assert client.post("/query", json={"question": "hi"}).status_code == 422


def test_retrieve_works_without_llm(client) -> None:
    r = client.post(
        "/retrieve",
        json={"question": "auction notice days for pledged gold", "mode": "bm25", "top_k": 3},
    )
    assert r.status_code == 200
    res = r.json()["results"]
    assert 0 < len(res) <= 3 and res[0]["doc_id"] == "fixture_gold_circ"


def test_feedback_appends(client, fixture_cfg) -> None:
    path = fixture_cfg.path("logs/feedback.jsonl")
    before = path.read_text().count("\n") if path.exists() else 0
    r = client.post("/feedback", json={"request_id": "abc", "rating": "up", "comment": "nice"})
    assert r.status_code == 200
    assert path.read_text().count("\n") == before + 1
    assert client.post("/feedback", json={"request_id": "abc", "rating": "meh"}).status_code == 422


def test_request_id_propagates(client) -> None:
    r = client.get("/health", headers={"X-Request-ID": "my-id-123"})
    assert r.headers["X-Request-ID"] == "my-id-123"


def test_stream_events(client) -> None:
    with client.stream(
        "POST",
        "/query/stream",
        json={"question": "What is the maximum LTV for gold jewellery loans?"},
    ) as r:
        text = "".join(r.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    assert events[0] == "retrieval" and events[-1] == "done"
    done = json.loads(text.strip().split("data: ")[-1])
    assert "citations" in done and "latency_ms" in done


def test_page_image_png(client) -> None:
    r = client.get("/documents/acme_ar_fy2024/pages/2")
    assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get("/documents/acme_ar_fy2024/pages/99").status_code == 404
    assert client.get("/documents/nope/pages/1").status_code == 404


def test_retrieval_only_mode(fixture_cfg, fixture_index) -> None:
    from finsight.api.deps import build_state
    from finsight.api.main import create_app

    app = create_app()
    st = build_state(fixture_cfg, warmup=False)
    st.llm = None
    st.answerer.llm = None
    st.llm_error = "GROQ_API_KEY is not set"
    app.state.fs = st
    with TestClient(app) as c:
        r = c.post("/query", json={"question": "What is the LTV for gold loans?"})
        assert r.status_code == 503 and r.json()["sources"]
        assert c.get("/ready").json()["llm_available"] is False


def test_rate_limit(fixture_cfg, fixture_index) -> None:
    from finsight.api.deps import IPRateLimiter

    lim = IPRateLimiter(2)
    assert lim.allow("1.1.1.1") and lim.allow("1.1.1.1") and not lim.allow("1.1.1.1")
    assert lim.allow("2.2.2.2")
