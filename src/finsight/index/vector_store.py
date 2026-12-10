"""Qdrant vector store: server mode (QDRANT_URL) or embedded local mode (QDRANT_PATH)."""

from __future__ import annotations

import atexit
import logging
import uuid
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from finsight.config import AppConfig
from finsight.retrieval.types import Filters

log = logging.getLogger(__name__)

PAYLOAD_INDEXES = {
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "company": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "chunk_type": models.PayloadSchemaType.KEYWORD,
}
_CLIENTS: dict[str, QdrantClient] = {}


def get_client(cfg: AppConfig) -> QdrantClient:
    """One client per URL/path per process (embedded mode locks its folder)."""
    if cfg.env.qdrant_url:
        key = cfg.env.qdrant_url
        if key not in _CLIENTS:
            _CLIENTS[key] = QdrantClient(url=key, timeout=30)
    else:
        path = cfg.qdrant_path
        path.mkdir(parents=True, exist_ok=True)
        key = str(path)
        if key not in _CLIENTS:
            _CLIENTS[key] = QdrantClient(path=key)
    return _CLIENTS[key]


def close_clients() -> None:
    """Close all cached clients (tests / shutdown)."""
    for c in _CLIENTS.values():
        c.close()
    _CLIENTS.clear()


atexit.register(close_clients)  # avoid noisy embedded-Qdrant errors at interpreter shutdown


def model_short(model: str) -> str:
    """'BAAI/bge-small-en-v1.5' -> 'bge-small-en-v1-5'."""
    return model.split("/")[-1].lower().replace(".", "-")


def collection_name(cfg: AppConfig, strategy: str, model: str | None = None) -> str:
    """finsight_<strategy>_<model_short>[-onnx]."""
    m = model_short(model or cfg.retrieval.embedder.model)
    if cfg.retrieval.embedder.backend == "onnx":
        m += "-onnx"
    return f"{cfg.retrieval.index.collection_prefix}_{strategy}_{m}"


def point_id(chunk_id: str) -> str:
    """Deterministic UUID5 from chunk_id, so re-indexing is idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"finsight:{chunk_id}"))


def to_qdrant_filter(filters: Filters | None) -> models.Filter | None:
    """Translate Filters into a Qdrant filter (AND across fields, OR within a field)."""
    if filters is None or filters.is_empty():
        return None
    must: list[models.Condition] = []
    for key, values in (
        ("company", filters.company),
        ("fiscal_year", filters.fiscal_year),
        ("doc_type", filters.doc_type),
        ("doc_id", filters.doc_ids),
    ):
        if values:
            must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(values))))
    return models.Filter(must=must)


class VectorStore:
    """Thin wrapper around a Qdrant collection for one (strategy, model)."""

    def __init__(self, cfg: AppConfig, strategy: str, model: str | None = None) -> None:
        self.cfg = cfg
        self.client = get_client(cfg)
        self.name = collection_name(cfg, strategy, model)

    def ensure(self, dim: int, recreate: bool = False) -> None:
        """Create the collection (cosine) and payload indexes if missing."""
        exists = self.client.collection_exists(self.name)
        if exists and recreate:
            self.client.delete_collection(self.name)
            exists = False
        if not exists:
            self.client.create_collection(
                self.name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            if self.cfg.env.qdrant_url:  # payload indexes only matter in server mode
                for field, schema in PAYLOAD_INDEXES.items():
                    self.client.create_payload_index(self.name, field, field_schema=schema)

    def upsert(self, payloads: list[dict[str, Any]], vectors: np.ndarray) -> None:
        """Upsert in batches with deterministic IDs."""
        bs = self.cfg.retrieval.index.upsert_batch
        for i in range(0, len(payloads), bs):
            batch = payloads[i : i + bs]
            self.client.upsert(
                self.name,
                points=[
                    models.PointStruct(id=point_id(p["chunk_id"]), vector=v.tolist(), payload=p)
                    for p, v in zip(batch, vectors[i : i + bs], strict=True)
                ],
                wait=True,
            )

    def count(self) -> int:
        """Number of points in the collection."""
        return int(self.client.count(self.name, exact=True).count)

    def search(
        self, vector: np.ndarray, k: int, filters: Filters | None = None
    ) -> list[tuple[dict[str, Any], float]]:
        """Top-k (payload, cosine score)."""
        res = self.client.query_points(
            self.name,
            query=vector.tolist(),
            limit=k,
            query_filter=to_qdrant_filter(filters),
            with_payload=True,
        )
        return [(dict(p.payload or {}), float(p.score)) for p in res.points]
