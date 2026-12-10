"""Citation parsing, validation against provided sources, coverage and snippet selection."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from finsight.utils.text import split_sentences

_MARKER = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_ENTITY = re.compile(r"(?<=\s)[A-Z][a-zA-Z]{2,}")


@dataclass
class CitationReport:
    """Result of parsing/validating citations in an answer."""

    answer: str
    cited_ids: list[str]
    invalid_ids: list[str]
    citations: list[dict[str, Any]] = field(default_factory=list)
    coverage: float = 1.0


_BRACKETS = re.compile(r"[【［〔\[]\s*(S\d+(?:\s*[,;，、]\s*S\d+)*)\s*[】］〕\]]")


def normalize_answer(text: str) -> str:
    """NFKC + canonical '[S1]' markers (some models emit 【S1】 or full-width brackets)."""
    text = unicodedata.normalize("NFKC", text)
    text = _BRACKETS.sub(lambda m: "[" + re.sub(r"\s*[,;，、]\s*", ", ", m.group(1)) + "]", text)
    return text.strip()


def parse_markers(text: str) -> list[str]:
    """All cited source ids in order of first appearance ('[S1][S3]', '[S1, S2]')."""
    out: list[str] = []
    for m in _MARKER.finditer(text):
        for sid in re.split(r"\s*[,;]\s*", m.group(1)):
            if sid not in out:
                out.append(sid)
    return out


def strip_invalid(text: str, valid: set[str]) -> str:
    """Remove citation ids that are not among the provided sources."""

    def fix(m: re.Match[str]) -> str:
        ids = [s for s in re.split(r"\s*[,;]\s*", m.group(1)) if s in valid]
        return "".join(f"[{s}]" for s in ids)

    return re.sub(r" +([.,;])", r"\1", _MARKER.sub(fix, text))


def is_factual(sentence: str) -> bool:
    """Heuristic: a sentence with a digit or a capitalized entity (not sentence-initial)."""
    s = _MARKER.sub("", sentence)
    return bool(re.search(r"\d", s)) or bool(_ENTITY.search(" " + s[1:]))


def citation_coverage(text: str) -> float:
    """Fraction of factual sentences that carry at least one citation marker."""
    sents = [s for s in split_sentences(text) if s.strip()]
    factual = [s for s in sents if is_factual(s)]
    if not factual:
        return 1.0
    return sum(1 for s in factual if _MARKER.search(s)) / len(factual)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower().replace(",", "")))


def best_snippet(chunk_text: str, claims: list[str], max_sentences: int = 2) -> str:
    """The 1-2 chunk sentences (or table rows) with the highest lexical overlap with the claims."""
    claim_toks = set().union(*(_tokens(_MARKER.sub("", c)) for c in claims)) if claims else set()
    units = [ln for ln in chunk_text.splitlines() if ln.strip().startswith("|")]
    units += split_sentences(
        "\n".join(ln for ln in chunk_text.splitlines() if not ln.strip().startswith("|"))
    )
    units = [u.strip() for u in units if u.strip() and not set(u.strip()) <= set("|- ")]
    if not units:
        return chunk_text[:300]
    scored = sorted(enumerate(units), key=lambda iu: (-len(_tokens(iu[1]) & claim_toks), iu[0]))[
        :max_sentences
    ]
    return " … ".join(u for _, u in sorted(scored))[:600]


def page_of(chunk: dict[str, Any], snippet: str) -> int:
    """Page a snippet comes from inside a (possibly 2-page) chunk, via recorded page offsets."""
    offsets = chunk.get("page_offsets") or []
    if not offsets or not snippet:
        return int(chunk["page_start"])
    first = snippet.split(" … ")[0].strip()[:80]
    pos = chunk["display_text"].find(first) if first else -1
    if pos < 0:
        return int(chunk["page_start"])
    page = int(chunk["page_start"])
    for off, pg in offsets:
        if pos >= off:
            page = int(pg)
    return page


def validate_citations(
    answer: str, sources: dict[str, dict[str, Any]], scores: dict[str, float] | None = None
) -> CitationReport:
    """Parse markers, strip invalid ids, and build citation records with snippets."""
    scores = scores or {}
    answer = normalize_answer(answer)
    cited = parse_markers(answer)
    invalid = [s for s in cited if s not in sources]
    clean = strip_invalid(answer, set(sources)) if invalid else answer
    valid = [s for s in cited if s in sources]
    sentences = split_sentences(clean)
    citations = []
    for sid in valid:
        c = sources[sid]
        claims = [s for s in sentences if f"[{sid}]" in s] or sentences
        snippet = best_snippet(c["display_text"], claims)
        citations.append(
            {
                "source_id": sid,
                "doc_id": c["doc_id"],
                "title": c["title"],
                # attribute the page from the single best-matching sentence
                "page": page_of(c, best_snippet(c["display_text"], claims, max_sentences=1)),
                "page_start": int(c["page_start"]),
                "page_end": int(c["page_end"]),
                "snippet": snippet,
                "score": float(scores.get(sid, 0.0)),
                "chunk_id": c["chunk_id"],
            }
        )
    return CitationReport(clean, valid, invalid, citations, citation_coverage(clean))
