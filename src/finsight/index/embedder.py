"""Sentence-transformers embedder with query prefixes and an on-disk embedding cache."""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from finsight.config import EmbedderConfig
from finsight.utils.cache import get_cache, sha256_text

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load_onnx(name: str):  # noqa: ANN202
    from fastembed import TextEmbedding

    log.info("loading ONNX embedder %s (fastembed)", name)
    return TextEmbedding(name)


@lru_cache(maxsize=4)
def _load_model(name: str, device: str):  # noqa: ANN202
    from sentence_transformers import SentenceTransformer

    log.info("loading embedder %s on %s", name, device)
    return SentenceTransformer(name, device=device)


class Embedder:
    """Encodes passages (no prefix) and queries (model-specific instruction prefix)."""

    def __init__(self, cfg: EmbedderConfig, cache_dir: str | None = None) -> None:
        self.cfg = cfg
        self.model_name = cfg.model
        self.cache = get_cache(cache_dir) if cache_dir else None

    @property
    def model(self):  # noqa: ANN201
        return _load_model(self.model_name, self.cfg.device)

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        if self.cfg.backend == "onnx":
            return int(len(self._encode(["dim"])[0]))
        m = self.model
        get_dim = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
        return int(get_dim())

    @property
    def query_prefix(self) -> str:
        """Instruction prefix for queries (empty if the model needs none)."""
        return self.cfg.query_prefixes.get(self.model_name, "")

    def format_query(self, query: str) -> str:
        """Query text as fed to the model (prefix + query)."""
        return f"{self.query_prefix}{query}"

    def _encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if self.cfg.backend == "onnx":
            vecs = np.asarray(
                list(_load_onnx(self.model_name).embed(texts, batch_size=self.cfg.batch_size)),
                dtype=np.float32,
            )
            if self.cfg.normalize:
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            return vecs
        vecs = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Embed passages, using the disk cache keyed by (model, sha256(text))."""
        out: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        tag = self.model_name + (":onnx" if self.cfg.backend == "onnx" else "")
        keys = [f"{tag}:{sha256_text(t)}" for t in texts]
        if self.cache is not None:
            for i, k in enumerate(keys):
                hit = self.cache.get(k)
                if hit is not None:
                    out[i] = np.frombuffer(hit, dtype=np.float32)
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            log.info(
                "embedding %d/%d passages (%d cached)",
                len(missing),
                len(texts),
                len(texts) - len(missing),
            )
            vecs = self._encode([texts[i] for i in missing], show_progress)
            for i, v in zip(missing, vecs, strict=True):
                out[i] = v
                if self.cache is not None:
                    self.cache.set(keys[i], v.tobytes())
        return np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)  # type: ignore[arg-type]

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query (with the model's instruction prefix)."""
        return self._encode([self.format_query(query)])[0]
