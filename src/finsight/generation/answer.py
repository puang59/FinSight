"""answer_question: retrieve -> abstain? -> prompt -> LLM -> citations -> guardrails -> result."""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from finsight.config import AppConfig
from finsight.generation.citations import validate_citations
from finsight.generation.guardrails import (
    abstention_message,
    check_input,
    is_abstention,
    should_abstain,
    summarize_flags,
    unsupported_numbers,
)
from finsight.generation.llm_client import LLMClient
from finsight.generation.prompts import build_user_prompt, load_prompt
from finsight.retrieval.retriever import RetrievalResult, Retriever
from finsight.retrieval.types import Filters

log = logging.getLogger(__name__)


class AnswerResult(BaseModel):
    """Everything the API/UI/eval needs about one answer."""

    question: str
    answer: str
    abstained: bool
    citations: list[dict[str, Any]] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    retrieval: RetrievalResult | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    tokens: dict[str, int] = Field(default_factory=lambda: {"in": 0, "out": 0})
    est_cost_usd: float = 0.0
    prompt_version: str = ""
    model: str = ""
    provider: str = ""
    citation_coverage: float = 1.0
    top_score: float | None = None

    @property
    def context_chunks(self) -> list[dict[str, Any]]:
        """Chunks given to the LLM (for RAGAS contexts)."""
        return [r.chunk for r in self.retrieval.results] if self.retrieval else []


class AnswerSettings(BaseModel):
    """Per-call knobs used by the ablation (A-D configs)."""

    mode: str = "hybrid_rerank"
    top_k: int | None = None
    guardrails: bool = True
    prompt: str = "grounded"  # grounded | naive
    auto_filters: bool = False
    abstain_threshold: float | None = None


class Answerer:
    """Wires a Retriever and an LLMClient together."""

    def __init__(self, cfg: AppConfig, retriever: Retriever, llm: LLMClient | None) -> None:
        self.cfg = cfg
        self.retriever = retriever
        self.llm = llm
        pdir = cfg.path(cfg.llm.prompts.dir)
        self.system = load_prompt(str(pdir / cfg.llm.prompts.system))
        self.naive = load_prompt(str(pdir / cfg.llm.prompts.naive_system))
        self.user_tmpl = load_prompt(str(pdir / cfg.llm.prompts.user))
        self.strict = load_prompt(str(pdir / "strict_retry.md"))

    def retrieve(
        self, question: str, filters: Filters | None, settings: AnswerSettings
    ) -> RetrievalResult:
        """Retrieval step only (used by /retrieve and the streaming endpoint)."""
        return self.retriever.search(
            question,
            mode=settings.mode,
            filters=filters,
            k=settings.top_k or self.cfg.retrieval.top_k_final,
            auto_filters=settings.auto_filters,
        )

    def answer(
        self,
        question: str,
        filters: Filters | None = None,
        settings: AnswerSettings | None = None,
        retrieval: RetrievalResult | None = None,
    ) -> AnswerResult:
        """Full pipeline for one question."""
        settings = settings or AnswerSettings()
        t0 = time.perf_counter()
        gcfg = self.cfg.retrieval.guardrails
        input_flags = check_input(question, gcfg.max_question_chars)
        pre_ms = retrieval.latency_ms.get("total", 0.0) if retrieval is not None else 0.0
        ret = retrieval or self.retrieve(question, filters, settings)
        latency = {
            "retrieve": sum(
                v for k, v in ret.latency_ms.items() if k in ("dense", "bm25", "fusion")
            ),
            "rerank": ret.latency_ms.get("rerank", 0.0),
        }
        system = self.system if settings.prompt == "grounded" else self.naive
        base = AnswerResult(
            question=question,
            answer="",
            abstained=False,
            retrieval=ret,
            prompt_version=system.version,
            model=self.llm.model if self.llm else "none",
            provider=self.llm.provider_name if self.llm else "none",
            top_score=ret.top_rerank_score,
        )
        threshold = (
            settings.abstain_threshold
            if settings.abstain_threshold is not None
            else gcfg.abstain_threshold
        )
        # 1) pre-generation abstention (saves an LLM call, prevents hallucination)
        if not ret.results or (
            settings.guardrails and should_abstain(ret.top_rerank_score, threshold)
        ):
            base.answer = abstention_message("The retrieved passages do not look relevant enough.")
            base.abstained = True
            base.flags = summarize_flags(input_flags, ["low_retrieval_confidence"])
            latency["llm"] = 0.0
            latency["total"] = (time.perf_counter() - t0) * 1000 + pre_ms
            base.latency_ms = latency
            return base
        if self.llm is None:
            raise RuntimeError("no LLM configured (retrieval-only mode)")

        chunks = [r.chunk for r in ret.results]
        scores = {f"S{i}": r.score for i, r in enumerate(ret.results, start=1)}
        user, mapping = build_user_prompt(self.user_tmpl.text, question, chunks)
        llm_t = time.perf_counter()
        res = self.llm.generate(system.text, user)
        queue_ms = float(res.extra.get("queue_ms", 0.0))
        llm_ms = res.latency_ms
        tokens_in, tokens_out = res.input_tokens, res.output_tokens
        flags: list[str] = list(input_flags)
        warnings: list[str] = []
        report = validate_citations(res.text, mapping, scores)
        abstained = is_abstention(res.text)

        if settings.guardrails and not abstained:
            # 2) zero valid citations -> retry once with a stricter instruction, or abstain
            if not report.citations:
                flags.append("ungrounded")
                if gcfg.ungrounded_action == "retry":
                    res = self.llm.generate(system.text + "\n\n" + self.strict.text, user)
                    queue_ms += float(res.extra.get("queue_ms", 0.0))
                    llm_ms += res.latency_ms
                    tokens_in += res.input_tokens
                    tokens_out += res.output_tokens
                    report = validate_citations(res.text, mapping, scores)
                    abstained = is_abstention(res.text)
                if not report.citations and not abstained:
                    abstained = True
            # 3) numeric consistency against the CITED chunks only
            if not abstained:
                cited = [mapping[c["source_id"]]["display_text"] for c in report.citations]
                bad = unsupported_numbers(report.answer, cited)
                if bad:
                    flags.append("unsupported_number")
                    warnings.append("Numbers not found in the cited sources: " + ", ".join(bad))
        if report.invalid_ids:
            flags.append("invalid_citation")
        # provider-measured model time; client-side free-tier queueing is reported separately
        latency["llm"] = llm_ms
        latency["queue"] = queue_ms
        wall = (time.perf_counter() - llm_t) * 1000
        latency["total"] = (time.perf_counter() - t0) * 1000 + pre_ms - wall + llm_ms

        if abstained:
            detail = ""
            if ABSTAIN in res.text:
                detail = res.text.split(ABSTAIN, 1)[1].lstrip(": ").strip()
            base.answer = abstention_message(detail)
            base.citations = []
        else:
            base.answer = report.answer
            base.citations = report.citations
        base.abstained = abstained
        base.flags = summarize_flags(flags)
        base.warnings = warnings
        base.latency_ms = latency
        base.tokens = {"in": tokens_in, "out": tokens_out}
        base.est_cost_usd = self.llm.cost_usd(tokens_in, tokens_out)
        base.citation_coverage = report.coverage
        base.model = res.model or base.model
        return base

    def prepare(
        self, question: str, ret: RetrievalResult, settings: AnswerSettings
    ) -> tuple[str, str, dict[str, dict[str, Any]], bool]:
        """(system, user, source mapping, abstain_now) for streaming callers."""
        system = self.system if settings.prompt == "grounded" else self.naive
        threshold = (
            settings.abstain_threshold
            if settings.abstain_threshold is not None
            else self.cfg.retrieval.guardrails.abstain_threshold
        )
        abstain = not ret.results or (
            settings.guardrails and should_abstain(ret.top_rerank_score, threshold)
        )
        user, mapping = build_user_prompt(
            self.user_tmpl.text, question, [r.chunk for r in ret.results]
        )
        return system.text, user, mapping, abstain

    def finalize_streamed(
        self, question: str, ret: RetrievalResult, text: str, latency: dict[str, float]
    ) -> AnswerResult:
        """Post-generation checks for a streamed answer (no ungrounded retry)."""
        scores = {f"S{i}": r.score for i, r in enumerate(ret.results, start=1)}
        _, mapping = build_user_prompt(
            self.user_tmpl.text, question, [r.chunk for r in ret.results]
        )
        report = validate_citations(text, mapping, scores)
        flags: list[str] = []
        warnings: list[str] = []
        abstained = is_abstention(text)
        if not abstained and not report.citations:
            flags.append("ungrounded")
        if not abstained:
            cited = [mapping[c["source_id"]]["display_text"] for c in report.citations]
            bad = unsupported_numbers(report.answer, cited)
            if bad:
                flags.append("unsupported_number")
                warnings.append("Numbers not found in the cited sources: " + ", ".join(bad))
        if report.invalid_ids:
            flags.append("invalid_citation")
        detail = text.split(ABSTAIN, 1)[1].lstrip(": ").strip() if abstained else ""
        return AnswerResult(
            question=question,
            answer=abstention_message(detail) if abstained else report.answer,
            abstained=abstained,
            citations=[] if abstained else report.citations,
            flags=flags,
            warnings=warnings,
            retrieval=ret,
            latency_ms=latency,
            prompt_version=self.system.version,
            model=self.llm.model if self.llm else "none",
            provider=self.llm.provider_name if self.llm else "none",
            citation_coverage=report.coverage,
            top_score=ret.top_rerank_score,
        )


ABSTAIN = "INSUFFICIENT_CONTEXT"
