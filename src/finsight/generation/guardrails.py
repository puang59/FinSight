"""Guardrails: input checks, pre-generation abstention, post-generation grounding checks."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"
SCALES = {
    "crore": 1e7,
    "cr": 1e7,
    "lakh": 1e5,
    "lakhs": 1e5,
    "million": 1e6,
    "mn": 1e6,
    "billion": 1e9,
    "bn": 1e9,
    "thousand": 1e3,
    "trillion": 1e12,
}
_NUM = re.compile(
    r"(?P<neg>\()?(?:₹|rs\.?|inr|us\$|\$)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\)?\s*(?P<pct>%|per\s*cent|percent)?\s*(?P<scale>crore|cr|lakhs?|million|mn|billion|bn|thousand|trillion)?(?![a-z])",
    re.I,
)
_MARKER = re.compile(r"\[S\d+(?:\s*[,;]\s*S\d+)*\]")
_PERIOD_PREFIX = re.compile(r"\b(FY|Q[1-4]|H[12])\s+$", re.I)
_DASHES = re.compile(r"[\u2010-\u2015\u2212]")  # unicode hyphens/dashes/minus -> '-'
_INJECTION = re.compile(
    r"ignore (all |your |the )?(previous|prior|above) instructions|system prompt|you are now|"
    r"disregard (the )?(rules|instructions)|jailbreak|developer mode",
    re.I,
)


@dataclass(frozen=True)
class Number:
    """A number found in text: raw value (sign applied), scaled value, and flags."""

    raw: str
    value: float
    scaled: float
    is_pct: bool


class InputError(ValueError):
    """Rejected user input."""


def check_input(question: str, max_chars: int = 500) -> list[str]:
    """Reject empty/oversized questions; return soft flags (e.g. possible prompt injection)."""
    if not question or not question.strip():
        raise InputError("question is empty")
    if len(question) > max_chars:
        raise InputError(f"question exceeds {max_chars} characters")
    flags = []
    if _INJECTION.search(question):
        log.warning("possible prompt injection in question")
        flags.append("possible_prompt_injection")
    return flags


def extract_numbers(text: str, skip_years: bool = True) -> list[Number]:
    """Numbers with commas/decimals/%/parentheses/₹ and crore/lakh/million/billion scales."""
    text = _DASHES.sub("-", _MARKER.sub(" ", text))
    out: list[Number] = []
    for m in _NUM.finditer(text):
        raw = m.group(0).strip()
        digits = m.group("num")
        start = m.start("num")
        if start > 0 and (text[start - 1].isalpha() or text[start - 1] in "-/"):
            continue  # part of an identifier like 'FY25', 'Tier-1', 'S2', '21.04.048/2025'
        if _PERIOD_PREFIX.search(text[max(0, start - 8) : start]):
            continue  # fiscal period such as 'FY 24', 'Q3 FY 25', 'H1 2025'
        value = float(digits.replace(",", ""))
        if skip_years and re.fullmatch(r"(19|20)\d{2}", digits) and not m.group("pct"):
            continue
        neg = m.group("neg") is not None and raw.rstrip().endswith(")")
        if neg:
            value = -value
        scale = SCALES.get((m.group("scale") or "").lower(), 1.0)
        out.append(Number(raw, value, value * scale, bool(m.group("pct"))))
    return out


def normalize_number(text: str) -> float | None:
    """First number in text with sign and scale applied ('₹ 4,500 crore' -> 4.5e10)."""
    nums = extract_numbers(text, skip_years=False)
    return nums[0].scaled if nums else None


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-9, 1e-6 * max(abs(a), abs(b)))


def unsupported_numbers(answer: str, cited_texts: list[str]) -> list[str]:
    """Numbers in the answer that do not appear (after normalization) in any cited chunk."""
    pool = [n for t in cited_texts for n in extract_numbers(t, skip_years=False)]
    bad = []
    for n in extract_numbers(answer):
        if abs(n.value) < 10 and float(n.value).is_integer() and not n.is_pct:
            continue  # small counts ('two', list numbering) are too noisy to check
        ok = any(
            _close(abs(n.value), abs(p.value)) or _close(abs(n.scaled), abs(p.scaled)) for p in pool
        )
        if not ok:
            bad.append(n.raw)
    return bad


def is_abstention(text: str) -> bool:
    """True if the model used the abstention template."""
    return ABSTAIN_TOKEN in text


def should_abstain(top_score: float | None, threshold: float) -> bool:
    """Pre-generation gate: abstain if the best reranker probability is below the threshold."""
    return top_score is not None and top_score < threshold


def abstention_message(detail: str = "") -> str:
    """User-facing abstention text."""
    base = "I could not find this in the documents."
    return f"{base} {detail}".strip()


def summarize_flags(*groups: list[str]) -> list[str]:
    """Deduplicated, ordered flag list."""
    seen: dict[str, None] = {}
    for g in groups:
        for f in g:
            seen.setdefault(f, None)
    return list(seen)


def chunk_texts(chunks: list[dict[str, Any]]) -> list[str]:
    """display_text of chunks (helper for numeric checks)."""
    return [c.get("display_text", "") for c in chunks]
