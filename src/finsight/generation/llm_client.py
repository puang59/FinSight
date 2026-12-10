"""LLMClient: one wrapper for every provider call (retries, rate limit, cache, accounting)."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import asdict

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from finsight.config import AppConfig
from finsight.generation.providers import (
    AnthropicProvider,
    FakeProvider,
    GeminiProvider,
    GroqProvider,
    LLMProvider,
    LLMResult,
    OllamaProvider,
    ProviderError,
)
from finsight.utils.cache import get_cache, sha256_text

log = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """The configured provider cannot be used (e.g. missing API key)."""


def make_provider(cfg: AppConfig) -> LLMProvider:
    """Build the provider named in config/env; raises LLMUnavailableError if no key is set."""
    name = cfg.llm.provider
    model = cfg.llm.models.get(name, "")
    env = cfg.env
    if name == "fake":
        return FakeProvider(model or "fake-echo-1")
    if name == "groq":
        if not env.groq_api_key:
            raise LLMUnavailableError("GROQ_API_KEY is not set")
        return GroqProvider(model, env.groq_api_key, cfg.llm.timeout_s)  # pragma: no cover
    if name == "gemini":
        if not env.gemini_api_key:
            raise LLMUnavailableError("GEMINI_API_KEY is not set")
        return GeminiProvider(model, env.gemini_api_key, cfg.llm.timeout_s)  # pragma: no cover
    if name == "ollama":  # pragma: no cover
        return OllamaProvider(model, env.ollama_base_url, cfg.llm.timeout_s)
    if name == "anthropic":  # pragma: no cover
        return AnthropicProvider(model, cfg.llm.effort, cfg.llm.timeout_s)
    raise LLMUnavailableError(f"unknown LLM provider {name!r}")


class RateLimiter:
    """Sliding-window limiter on requests/min and (estimated) tokens/min, for free tiers."""

    def __init__(self, rpm: int, tpm: int = 0) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.calls: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def acquire(self, tokens: int = 0) -> None:
        """Block until both a request slot and enough token budget are free."""
        if self.rpm <= 0 and self.tpm <= 0:
            return
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0][0] > 60:
                    self.calls.popleft()
                used = sum(t for _, t in self.calls)
                rpm_ok = self.rpm <= 0 or len(self.calls) < self.rpm
                tpm_ok = self.tpm <= 0 or not self.calls or used + tokens <= self.tpm
                if rpm_ok and tpm_ok:
                    self.calls.append((now, tokens))
                    return
                wait = 60 - (now - self.calls[0][0]) + 0.05
            time.sleep(max(wait, 0.05))  # pragma: no cover


def _log_retry(state: RetryCallState) -> None:  # pragma: no cover
    exc = state.outcome.exception() if state.outcome else None
    log.warning("LLM call failed (attempt %d): %s", state.attempt_number, exc)


class LLMClient:
    """Retries (429/5xx/timeouts only), rate limiting, optional disk cache, token accounting."""

    def __init__(self, cfg: AppConfig, provider: LLMProvider | None = None) -> None:
        self.cfg = cfg
        self.provider = provider or make_provider(cfg)
        self.limiter = RateLimiter(cfg.llm.requests_per_minute, cfg.llm.tokens_per_minute)
        self.use_cache = cfg.llm.use_cache
        self.cache = get_cache(str(cfg.path(cfg.llm.cache_dir))) if self.use_cache else None
        self.total_in = 0
        self.total_out = 0

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def provider_name(self) -> str:
        return self.provider.name

    def _key(self, system: str, user: str, max_tokens: int) -> str:
        digest = sha256_text(system + "\x00" + user)
        return f"{self.provider.name}:{self.provider.model}:{max_tokens}:{digest}"

    def generate(self, system: str, user: str, max_tokens: int | None = None) -> LLMResult:
        """Generate with cache lookup, rate limiting and retries."""
        max_tokens = max_tokens or self.cfg.llm.max_tokens
        key = self._key(system, user, max_tokens)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                res = LLMResult(**json.loads(hit))
                res.extra["cached"] = True
                return res

        queued = 0.0

        @retry(
            retry=retry_if_exception(lambda e: isinstance(e, ProviderError) and e.retryable),
            stop=stop_after_attempt(self.cfg.llm.max_retries),
            wait=wait_exponential_jitter(initial=2, max=60),
            before_sleep=_log_retry,
            reraise=True,
        )
        def _call() -> LLMResult:
            nonlocal queued
            t = time.perf_counter()
            self.limiter.acquire(len(system + user) // 4 + min(max_tokens, 400))
            queued += (time.perf_counter() - t) * 1000
            return self.provider.generate(system, user, max_tokens)

        res = _call()
        res.extra["queue_ms"] = queued  # client-side rate-limit wait, excluded from latency
        self.total_in += res.input_tokens
        self.total_out += res.output_tokens
        if self.cache is not None:
            self.cache.set(key, json.dumps(asdict(res)))
        return res

    def stream(self, system: str, user: str, max_tokens: int | None = None):  # noqa: ANN201
        """Yield text deltas; providers without streaming return the whole answer at once."""
        max_tokens = max_tokens or self.cfg.llm.max_tokens
        if self.cache is not None:  # identical prompt seen before: replay the cached answer
            hit = self.cache.get(self._key(system, user, max_tokens))
            if hit is not None:
                words = LLMResult(**json.loads(hit)).text.split(" ")
                for i, w in enumerate(words):
                    yield ("" if i == 0 else " ") + w
                return
        self.limiter.acquire(len(system + user) // 4 + min(max_tokens, 400))
        fn = getattr(self.provider, "stream", None)
        if fn is None:  # pragma: no cover
            yield self.provider.generate(system, user, max_tokens).text
            return
        yield from fn(system, user, max_tokens)

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Estimated cost from the per-provider price table (free tiers = 0)."""
        pin, pout = self.cfg.llm.prices.get(self.provider.name, [0.0, 0.0])
        return round(input_tokens / 1e6 * pin + output_tokens / 1e6 * pout, 6)
