"""Text normalization helpers shared by parsing, chunking, BM25 and guardrails."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import tiktoken

_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_SOFT_WRAP = re.compile(r"(?<![.\n:;])\n(?!\n)")
_MULTI_SPACE = re.compile(r"[ \t ]+")
_MULTI_NL = re.compile(r"\n{3,}")
_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")

# Some annual-report fonts map the rupee symbol onto the backtick glyph.
CHAR_MAP = {"`": "₹", "‐": "-", "‑": "-", "­": ""}


def dehyphenate(text: str) -> str:
    """Join words broken across lines with a hyphen ('finan-\\ncial' -> 'financial')."""
    return _HYPHEN_BREAK.sub("", text)


# Some report fonts render ₹ as a stray capital letter glued to the amount ("H67,347.4 crore",
# "K26,19,609", "J22.0"). Only amounts with a comma/decimal group are rewritten.
_RUPEE_GLYPH = re.compile(r"(?<![A-Za-z0-9])[HJK](?=\d{1,3}(?:,\d{2,3})*\.\d|\d{1,3}(?:,\d{2,3})+)")
_RUPEE_GLYPH_C = re.compile(r"(?<![A-Za-z0-9])C(?=\d{1,3}(?:,\d{2,3})+)")


def normalize_unicode(text: str) -> str:
    """NFKC-normalize and map known glyph substitutions."""
    text = unicodedata.normalize("NFKC", text)
    for a, b in CHAR_MAP.items():
        text = text.replace(a, b)
    text = _RUPEE_GLYPH.sub("₹ ", text)
    return _RUPEE_GLYPH_C.sub("₹ ", text)


def clean_text(text: str) -> str:
    """De-hyphenate, normalize unicode and collapse whitespace (keeps paragraph breaks)."""
    text = normalize_unicode(dehyphenate(text))
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MULTI_NL.sub("\n\n", text).strip()


def unwrap_lines(text: str) -> str:
    """Join soft-wrapped lines inside a paragraph into one line."""
    return _SOFT_WRAP.sub(" ", text)


def is_page_number(line: str) -> bool:
    """True for lines that are just a page number ('12', 'Page 3 of 10')."""
    return bool(_PAGE_NUM.match(line))


def line_signature(line: str) -> str:
    """Digit-insensitive key used to detect repeated headers/footers."""
    return _DIGITS.sub("#", line.strip().lower())


@lru_cache(maxsize=4)
def _encoder(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    """Token count used as a model-agnostic length proxy for chunk sizing."""
    return len(_encoder(encoding).encode(text, disallowed_special=()))


def encode(text: str, encoding: str = "cl100k_base") -> list[int]:
    """Token ids for text."""
    return _encoder(encoding).encode(text, disallowed_special=())


def decode(tokens: list[int], encoding: str = "cl100k_base") -> str:
    """Text for token ids."""
    return _encoder(encoding).decode(tokens)


_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"'₹0-9])")


def split_sentences(text: str) -> list[str]:
    """Light-weight sentence splitter (no model download)."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text.replace("\n", " "))]
    return [p for p in parts if p]
