"""Metadata filters: request filters + rule-based suggestions extracted from the question."""

from __future__ import annotations

import re

from finsight.config import CorpusConfig
from finsight.retrieval.types import Filters

_FY_LONG = re.compile(r"\b(?:fy|fiscal(?: year)?|financial year)\s*'?(\d{4}|\d{2})\b", re.I)
_RANGE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2,4})\b")
_YEAR = re.compile(r"\b(20\d{2})\b")


def extract_years(question: str) -> list[int]:
    """Fiscal years mentioned: 'FY2024', 'FY24', 'fiscal 2025', '2023-24' (-> 2024), '2024'."""
    years: set[int] = set()
    consumed: list[tuple[int, int]] = []
    for m in _RANGE.finditer(question):
        end = m.group(2)
        end_year = int(end) if len(end) == 4 else int(m.group(1)[:2] + end)
        if end_year == int(m.group(1)) + 1:
            years.add(end_year)
            consumed.append(m.span())
    for m in _FY_LONG.finditer(question):
        y = m.group(1)
        years.add(int(y) if len(y) == 4 else 2000 + int(y))
        consumed.append(m.span())
    for m in _YEAR.finditer(question):
        if not any(a <= m.start() < b for a, b in consumed):
            years.add(int(m.group(1)))
    return sorted(years)


def extract_companies(question: str, corpus: CorpusConfig) -> list[str]:
    """Companies whose name or alias appears in the question (word-boundary, case-insensitive)."""
    found: list[str] = []
    for doc in corpus.documents:
        names = {doc.company, *doc.aliases}
        for name in names:
            if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I):
                if doc.company not in found:
                    found.append(doc.company)
                break
    return found


def suggest_filters(question: str, corpus: CorpusConfig) -> Filters:
    """Suggested filters; applied only with auto_filters=true (wrong filters kill recall)."""
    companies = extract_companies(question, corpus)
    years = extract_years(question)
    known_years = {d.fiscal_year for d in corpus.documents if d.fiscal_year}
    years = [y for y in years if y in known_years]
    return Filters(company=companies or None, fiscal_year=years or None)


def merge_filters(explicit: Filters | None, suggested: Filters | None) -> Filters | None:
    """Explicit request filters win field-by-field over suggested ones."""
    if suggested is None or suggested.is_empty():
        return explicit
    if explicit is None or explicit.is_empty():
        return suggested
    data = suggested.model_dump()
    data.update({k: v for k, v in explicit.model_dump().items() if v})
    return Filters(**data)
