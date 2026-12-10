"""BM25 sparse index (rank_bm25) with a finance-aware tokenizer; doubles as the chunk store."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from finsight.config import BM25Config
from finsight.retrieval.types import Filters

log = logging.getLogger(__name__)

INDEX_VERSION = 2
_THOUSANDS = re.compile(r"(?<=\d),(?=\d)")
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.'][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an the and or but if of at by for with about against between into through during
    before after above below to from up down in out on off over under again further then once
    here there when where why how all any both each few more most other some such no nor not
    only own same so than too very s t can will just don should now is are was were be been
    being have has had having do does did doing i me my we our you your he him his she her it
    its they them their what which who whom this that these those am as until while would could
    shall may might must also per""".split()
)


def light_stem(token: str) -> str:
    """Very light suffix stripping (optional, ablated)."""
    if token.isdigit() or len(token) <= 4:
        return token
    for suf in ("ings", "ing", "ies", "ied", "es", "ed", "s"):
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return token


def tokenize(text: str, remove_stopwords: bool = True, stemming: bool = False) -> list[str]:
    """Lowercase; keep numbers ('11204.75') and finance terms ('tier-1', 'cet1')."""
    text = _THOUSANDS.sub("", text.lower())
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        tok = tok.strip(".'")
        if not tok:
            continue
        parts = [tok]
        if "-" in tok:
            parts += [p for p in tok.split("-") if p]
        for p in parts:
            if remove_stopwords and p in STOPWORDS:
                continue
            out.append(light_stem(p) if stemming else p)
    return out


class BM25Store:
    """BM25Okapi over chunk `text` + the chunk payloads (also used as the doc store)."""

    def __init__(self, cfg: BM25Config) -> None:
        self.cfg = cfg
        self.bm25: BM25Okapi | None = None
        self.chunks: list[dict[str, Any]] = []
        self.id_to_row: dict[str, int] = {}

    def _tok(self, text: str) -> list[str]:
        return tokenize(text, self.cfg.remove_stopwords, self.cfg.stemming)

    def build(self, chunks: list[dict[str, Any]]) -> None:
        """Index chunk texts."""
        self.chunks = chunks
        self.id_to_row = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self.bm25 = BM25Okapi([self._tok(c["text"]) for c in chunks], k1=self.cfg.k1, b=self.cfg.b)

    def save(self, path: Path) -> None:
        """Pickle the index + chunk payloads + version."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "version": INDEX_VERSION,
                    "cfg": self.cfg.model_dump(),
                    "bm25": self.bm25,
                    "chunks": self.chunks,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> BM25Store:
        """Load a pickled index (trusted, locally built file)."""
        with path.open("rb") as f:
            data = pickle.load(f)  # noqa: S301 - our own artifact
        if data.get("version") != INDEX_VERSION:
            raise ValueError(f"BM25 index version mismatch in {path}; rebuild with `make index`")
        store = cls(BM25Config(**data["cfg"]))
        store.bm25 = data["bm25"]
        store.chunks = data["chunks"]
        store.id_to_row = {c["chunk_id"]: i for i, c in enumerate(store.chunks)}
        return store

    def get(self, chunk_id: str) -> dict[str, Any] | None:
        """Chunk payload by id."""
        row = self.id_to_row.get(chunk_id)
        return None if row is None else self.chunks[row]

    def mask(self, filters: Filters | None) -> np.ndarray | None:
        """Boolean row mask for the filters (None = no filtering)."""
        if filters is None or filters.is_empty():
            return None
        return np.array([filters.matches(c) for c in self.chunks], dtype=bool)

    def search(
        self, query: str, k: int, filters: Filters | None = None
    ) -> list[tuple[dict[str, Any], float]]:
        """Top-k (payload, bm25 score); filtering is applied before taking the top-k."""
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built")
        q = self._tok(query)
        if not q:
            return []
        scores = np.asarray(self.bm25.get_scores(q), dtype=np.float64)
        m = self.mask(filters)
        if m is not None:
            scores = np.where(m, scores, -np.inf)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.array([], dtype=int)
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]
