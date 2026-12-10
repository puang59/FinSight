"""Disk cache helpers (embeddings, LLM responses)."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import diskcache


def sha256_text(text: str) -> str:
    """SHA-256 hex digest of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def get_cache(path: str) -> diskcache.Cache:
    """One shared diskcache.Cache per directory."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return diskcache.Cache(path, size_limit=2**31)
