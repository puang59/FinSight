import json

import pytest

from finsight.api.logging_utils import JsonFormatter, query_log_record
from finsight.generation.llm_client import (
    LLMClient,
    LLMUnavailableError,
    RateLimiter,
    make_provider,
)
from finsight.generation.providers import FakeProvider
from finsight.utils.timing import percentile, timed


def test_make_provider_without_key_raises(fixture_cfg) -> None:
    cfg = fixture_cfg.model_copy(deep=True)
    cfg.llm.provider = "groq"
    cfg.env.groq_api_key = None
    with pytest.raises(LLMUnavailableError):
        make_provider(cfg)
    cfg.llm.provider = "nope"
    with pytest.raises(LLMUnavailableError):
        make_provider(cfg)


def test_llm_client_cache_and_cost(fixture_cfg, tmp_path) -> None:
    cfg = fixture_cfg.model_copy(deep=True)
    cfg.llm.use_cache = True
    cfg.llm.cache_dir = str(tmp_path / "llm")
    fake = FakeProvider()
    client = LLMClient(cfg, fake)
    user = '<source id="S1" doc="d" page="1">\nRevenue was 10.\n</source>'
    a = client.generate("sys", user)
    b = client.generate("sys", user)
    assert a.text == b.text and fake.calls == 1 and b.extra.get("cached")
    assert client.cost_usd(1000, 1000) == 0.0
    assert "".join(client.stream("sys", user)).startswith("According")


def test_rate_limiter_allows_under_budget() -> None:
    lim = RateLimiter(rpm=5, tpm=1000)
    for _ in range(3):
        lim.acquire(100)
    assert len(lim.calls) == 3


def test_timing_helpers() -> None:
    sink: dict[str, float] = {}
    with timed(sink, "x"):
        pass
    assert sink["x"] >= 0
    assert percentile([1, 2, 3, 4], 50) in (2, 3) and percentile([], 95) == 0.0


def test_query_log_hashes_question() -> None:
    rec = query_log_record("rid", "/query", "Secret question?", log_questions=False, a=1)
    assert "question" not in rec and len(rec["question_hash"]) == 16
    assert query_log_record("r", "/q", "q?", log_questions=True)["question"] == "q?"


def test_json_formatter() -> None:
    import logging

    rec = logging.LogRecord("x", logging.INFO, "f", 1, "hello", None, None)
    rec.fields = {"request_id": "abc"}
    data = json.loads(JsonFormatter().format(rec))
    assert data["msg"] == "hello" and data["request_id"] == "abc"


def test_stream_replays_cache(fixture_cfg, tmp_path) -> None:
    cfg = fixture_cfg.model_copy(deep=True)
    cfg.llm.use_cache = True
    cfg.llm.cache_dir = str(tmp_path / "llm2")
    fake = FakeProvider()
    client = LLMClient(cfg, fake)
    user = '<source id="S1" doc="d" page="1">\nRevenue was 10.\n</source>'
    first = client.generate("sys", user).text
    calls = fake.calls
    assert "".join(client.stream("sys", user)) == first and fake.calls == calls
