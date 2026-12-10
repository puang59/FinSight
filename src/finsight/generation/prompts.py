"""Prompt loading (versioned) and prompt construction with source-tag escaping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

_SOURCE_TAG = re.compile(r"<\s*(/?)\s*(source|sources)\b", re.I)


@dataclass(frozen=True)
class Prompt:
    """A prompt template and its version string."""

    version: str
    text: str


@lru_cache(maxsize=16)
def load_prompt(path: str) -> Prompt:
    """Read a prompt file; a first line 'version: X' sets the version."""
    raw = Path(path).read_text(encoding="utf-8")
    first, _, rest = raw.partition("\n")
    if first.lower().startswith("version:"):
        return Prompt(first.split(":", 1)[1].strip(), rest.strip())
    return Prompt("unversioned", raw.strip())


def escape_source_text(text: str) -> str:
    """Neutralize <source>/<sources> tags inside document text (prompt-injection defense)."""
    return _SOURCE_TAG.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}", text)


def _attr(value: Any) -> str:
    return str(value).replace('"', "'").replace("<", "(").replace(">", ")")


def format_sources(chunks: list[dict[str, Any]]) -> tuple[str, dict[str, dict[str, Any]]]:
    """Render numbered <source> blocks; returns (text, {source_id: chunk})."""
    blocks = []
    mapping: dict[str, dict[str, Any]] = {}
    for i, c in enumerate(chunks, start=1):
        sid = f"S{i}"
        mapping[sid] = c
        pages = (
            str(c["page_start"])
            if c["page_start"] == c["page_end"]
            else f"{c['page_start']}-{c['page_end']}"
        )
        blocks.append(
            f'<source id="{sid}" doc="{_attr(c["title"])}" page="{pages}">\n'
            f"{escape_source_text(c['display_text'])}\n</source>"
        )
    return "\n".join(blocks), mapping


def build_user_prompt(
    template: str, question: str, chunks: list[dict[str, Any]]
) -> tuple[str, dict]:
    """Fill the user template (no volatile content: deterministic for caching/eval)."""
    sources, mapping = format_sources(chunks)
    text = template.replace("{sources}", sources).replace("{question}", question.strip())
    return text, mapping
