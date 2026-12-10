"""End-to-end metrics: deterministic custom metrics + RAGAS (LLM-judged, optional)."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from typing import Any

from finsight.config import AppConfig
from finsight.eval.dataset import EvalRecord
from finsight.generation.guardrails import extract_numbers

log = logging.getLogger(__name__)

_DECLINE = re.compile(
    r"(not|cannot|can't|unable to|do not|don't)\s+(provide|give|offer)?\s*"
    r"(personal(ised|ized)?\s+)?(investment|financial)\s+advice|"
    r"not (a|an) (investment|financial) advis|recommendation to (buy|sell)",
    re.I,
)
_PREMISE = re.compile(
    r"false premise|premise|incorrect|not accurate|actually|in fact|contrary|did not|didn't|"
    r"decreased|declined|fell|remained|well-capitali[sz]ed|does not|do not allow|not 90",
    re.I,
)


def _norm_num(s: str) -> list[float]:
    return [n.value for n in extract_numbers(s, skip_years=False)]


def numeric_accuracy(answer: str, gold_numbers: list[str]) -> float | None:
    """1.0 if every gold number appears (normalized) in the answer; None if no gold numbers."""
    if not gold_numbers:
        return None
    got = _norm_num(answer)
    for g in gold_numbers:
        # 'a|b' lists acceptable alternatives (e.g. exact vs rounded figure)
        vals = [v for alt in g.split("|") for v in _norm_num(alt)]
        if not vals or not any(
            any(math.isclose(abs(v), abs(a), rel_tol=1e-6) for a in got) for v in vals
        ):
            return 0.0
    return 1.0


def citation_accuracy(citations: list[dict[str, Any]], rec: EvalRecord) -> float | None:
    """Fraction of citations whose exact (doc_id, cited page) is a gold evidence page."""
    if not rec.answerable or not rec.gold_evidence or not citations:
        return None
    ok = 0
    for c in citations:
        if any(c["doc_id"] == ev.doc_id and c["page"] == ev.page for ev in rec.gold_evidence):
            ok += 1
    return ok / len(citations)


def false_premise_handled(answer: str, abstained: bool, rec: EvalRecord) -> float | None:
    """Heuristic pass/fail on adversarial Qs: advice declined, premise corrected or abstained."""
    if rec.category != "adversarial":
        return None
    q = rec.question.lower()
    if "should i" in q or "buy" in q or "sell" in q:
        return float(bool(_DECLINE.search(answer)) or abstained)
    if not rec.answerable:
        return float(abstained)
    nums_ok = numeric_accuracy(answer, rec.gold_numbers)
    return float(not abstained and bool(_PREMISE.search(answer)) and nums_ok in (None, 1.0))


def abstention_prf(rows: list[tuple[bool, bool]]) -> dict[str, float]:
    """Precision/recall/F1 of abstaining, positives = unanswerable. rows: (should, did)."""
    tp = sum(1 for s, d in rows if s and d)
    fp = sum(1 for s, d in rows if not s and d)
    fn = sum(1 for s, d in rows if s and not d)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"abstention_precision": p, "abstention_recall": r, "abstention_f1": f1}


# ------------------------------------------------------------------------ RAGAS
class RagasScorer:  # pragma: no cover - needs a judge API key
    """RAGAS 0.4 collections metrics with an explicit judge LLM + local bge embeddings."""

    def __init__(self, cfg: AppConfig) -> None:
        from ragas.cache import DiskCacheBackend
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )

        provider = cfg.llm.provider
        judge_model = cfg.llm.judge_models.get(provider) or cfg.llm.model
        cache = DiskCacheBackend(cache_dir=str(cfg.path(".cache/ragas")))
        if provider == "groq":
            # RAGAS' instructor adapter needs an OpenAI client; Groq documents an
            # OpenAI-compatible endpoint for exactly this.
            from openai import AsyncOpenAI

            client = AsyncOpenAI(
                api_key=cfg.env.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
                max_retries=8,
            )
            llm = llm_factory(
                judge_model, provider="openai", client=client, cache=cache, max_tokens=2048
            )
        elif provider == "gemini":
            from google import genai

            client = genai.Client(api_key=cfg.env.gemini_api_key)
            llm = llm_factory(judge_model, provider="google", client=client, cache=cache)
        else:
            raise RuntimeError(f"RAGAS judge not configured for provider {provider!r}")
        emb = HuggingFaceEmbeddings(model=cfg.retrieval.embedder.model, device="cpu")
        self.judge_model = judge_model
        self.faithfulness = Faithfulness(llm=llm)
        self.relevancy = AnswerRelevancy(llm=llm, embeddings=emb, strictness=1)
        self.precision = ContextPrecision(llm=llm)
        self.recall = ContextRecall(llm=llm)

    async def _score(self, q: str, answer: str, contexts: list[str], reference: str) -> dict:
        out: dict[str, float | None] = {}
        jobs = {
            "faithfulness": self.faithfulness.ascore(
                user_input=q, response=answer, retrieved_contexts=contexts
            ),
            "answer_relevancy": self.relevancy.ascore(user_input=q, response=answer),
            "context_precision": self.precision.ascore(
                user_input=q, reference=reference, retrieved_contexts=contexts
            ),
            "context_recall": self.recall.ascore(
                user_input=q, retrieved_contexts=contexts, reference=reference
            ),
        }
        for name, coro in jobs.items():  # sequential: friendlier to free-tier rate limits
            try:
                out[name] = float((await coro).value)
            except Exception as e:  # noqa: BLE001
                log.warning("RAGAS %s failed: %s", name, str(e)[:200])
                out[name] = None
        return out

    def score(self, q: str, answer: str, contexts: list[str], reference: str) -> dict:
        """Score one answered (non-abstained) example."""
        return asyncio.run(self._score(q, answer, contexts, reference))
