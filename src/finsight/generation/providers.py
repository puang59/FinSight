"""LLM providers behind one protocol: groq, gemini, ollama, anthropic, fake."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

log = logging.getLogger(__name__)


@dataclass
class LLMResult:
    """Normalized generation result."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    stop_reason: str = ""
    extra: dict = field(default_factory=dict)


class ProviderError(Exception):
    """Provider failure; `retryable` marks 429/5xx/timeouts."""

    def __init__(self, message: str, retryable: bool, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class LLMProvider(Protocol):
    """generate(system, user, max_tokens) -> LLMResult."""

    name: str
    model: str

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResult: ...


def _status_retryable(status: int | None) -> bool:
    return status is None or status == 429 or status >= 500


# ------------------------------------------------------------------------- fake
class FakeProvider:
    """Deterministic provider for tests/CI: cites the first source, or abstains if none."""

    name = "fake"

    def stream(self, system: str, user: str, max_tokens: int):  # noqa: ANN201
        """Word-by-word stream of the deterministic answer."""
        return fake_stream(self, system, user, max_tokens)

    def __init__(self, model: str = "fake-echo-1") -> None:
        self.model = model
        self.calls = 0

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResult:
        """Echo the first sentence of source S1 with an [S1] citation."""
        self.calls += 1
        t = time.perf_counter()
        m = re.search(r'<source id="S1"[^>]*>\n(.*?)\n</source>', user, re.S)
        if not m:
            text = "INSUFFICIENT_CONTEXT: no sources were provided."
        else:
            body = " ".join(m.group(1).split())
            first = re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0][:300]
            text = f"According to the documents, {first.rstrip('.')}. [S1]"
        return LLMResult(
            text=text,
            input_tokens=len((system + user).split()),
            output_tokens=len(text.split()),
            latency_ms=(time.perf_counter() - t) * 1000,
            model=self.model,
            stop_reason="end_turn",
        )


def fake_stream(provider: FakeProvider, system: str, user: str, max_tokens: int):  # noqa: ANN201
    """Yield the fake answer word by word."""
    res = provider.generate(system, user, max_tokens)
    for i, word in enumerate(res.text.split(" ")):
        yield ("" if i == 0 else " ") + word


# ------------------------------------------------------------------------- groq
class GroqProvider:  # pragma: no cover - network
    """Groq chat completions (free tier)."""

    name = "groq"

    def __init__(self, model: str, api_key: str, timeout_s: int) -> None:
        from groq import Groq

        self.model = model
        self.client = Groq(api_key=api_key, timeout=timeout_s, max_retries=0)

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResult:
        import groq

        t = time.perf_counter()
        kwargs: dict = {}
        if self.model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"  # reasoning model: keep hidden reasoning short
            kwargs["include_reasoning"] = False
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_completion_tokens=max_tokens,
                temperature=0,
                **kwargs,
            )
        except groq.APIStatusError as e:
            raise ProviderError(str(e), _status_retryable(e.status_code), e.status_code) from e
        except (groq.APIConnectionError, groq.APITimeoutError) as e:
            raise ProviderError(str(e), True) from e
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResult(
            text=choice.message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=(time.perf_counter() - t) * 1000,
            model=self.model,
            stop_reason=choice.finish_reason or "",
        )

    def stream(self, system: str, user: str, max_tokens: int):  # noqa: ANN201
        """Yield text deltas (Groq streaming chat completions)."""
        import groq

        kwargs: dict = {}
        if self.model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"
            kwargs["include_reasoning"] = False
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_completion_tokens=max_tokens,
                temperature=0,
                stream=True,
                **kwargs,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except groq.APIStatusError as e:
            raise ProviderError(str(e), _status_retryable(e.status_code), e.status_code) from e
        except (groq.APIConnectionError, groq.APITimeoutError) as e:
            raise ProviderError(str(e), True) from e


# ----------------------------------------------------------------------- gemini
class GeminiProvider:  # pragma: no cover - network
    """Google Gen AI SDK (AI Studio free tier)."""

    name = "gemini"

    def __init__(self, model: str, api_key: str, timeout_s: int) -> None:
        from google import genai

        self.model = model
        self.client = genai.Client(api_key=api_key, http_options={"timeout": timeout_s * 1000})

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResult:
        from google.genai import errors, types

        t = time.perf_counter()
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system, max_output_tokens=max_tokens, temperature=0
                ),
            )
        except errors.APIError as e:
            code = getattr(e, "code", None)
            raise ProviderError(str(e), _status_retryable(code), code) from e
        um = resp.usage_metadata
        return LLMResult(
            text=resp.text or "",
            input_tokens=(um.prompt_token_count or 0) if um else 0,
            output_tokens=(um.candidates_token_count or 0) if um else 0,
            latency_ms=(time.perf_counter() - t) * 1000,
            model=self.model,
            stop_reason=str(resp.candidates[0].finish_reason) if resp.candidates else "",
        )


# ----------------------------------------------------------------------- ollama
class OllamaProvider:  # pragma: no cover - network
    """Local Ollama server via its /api/chat endpoint."""

    name = "ollama"

    def __init__(self, model: str, base_url: str, timeout_s: int) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResult:
        import httpx

        t = time.perf_counter()
        try:
            r = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": 0},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=self.timeout_s,
            )
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ProviderError(str(e), _status_retryable(e.response.status_code)) from e
        except httpx.HTTPError as e:
            raise ProviderError(str(e), True) from e
        data = r.json()
        return LLMResult(
            text=data.get("message", {}).get("content", ""),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=(time.perf_counter() - t) * 1000,
            model=self.model,
            stop_reason=data.get("done_reason", ""),
        )


# -------------------------------------------------------------------- anthropic
class AnthropicProvider:  # pragma: no cover - network, paid
    """Claude via the official anthropic SDK (optional, paid)."""

    name = "anthropic"

    def __init__(self, model: str, effort: str, timeout_s: int) -> None:
        import anthropic

        self.model = model
        self.effort = effort
        self.client = anthropic.Anthropic(timeout=timeout_s, max_retries=0)

    def generate(self, system: str, user: str, max_tokens: int) -> LLMResult:
        import anthropic

        t = time.perf_counter()
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError as e:
            raise ProviderError(str(e), True, 429) from e
        except anthropic.APIStatusError as e:
            raise ProviderError(str(e), _status_retryable(e.status_code), e.status_code) from e
        except anthropic.APIConnectionError as e:
            raise ProviderError(str(e), True) from e
        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            log.warning("anthropic refusal (category=%s)", cat)
            text = "INSUFFICIENT_CONTEXT: the model declined to answer this request."
        else:
            text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResult(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=(time.perf_counter() - t) * 1000,
            model=resp.model,
            stop_reason=str(resp.stop_reason),
        )
