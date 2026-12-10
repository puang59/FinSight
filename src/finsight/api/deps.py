"""Application state: models/indexes loaded once at startup."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from finsight.config import AppConfig
from finsight.generation.answer import Answerer
from finsight.generation.llm_client import LLMClient, LLMUnavailableError
from finsight.retrieval.retriever import Retriever

log = logging.getLogger(__name__)


class IPRateLimiter:
    """In-memory sliding-window limit per client IP (protects the free LLM quota)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        """Record a hit; False if the IP exceeded its budget."""
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self.lock:
            q = self.hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


@dataclass
class AppState:
    """Everything the endpoints need."""

    cfg: AppConfig
    retriever: Retriever
    answerer: Answerer
    llm: LLMClient | None
    llm_error: str | None
    documents: list[dict]
    ready: bool = False
    limiter: IPRateLimiter = field(default_factory=lambda: IPRateLimiter(10))
    page_cache_dir: Path | None = None


def document_infos(cfg: AppConfig, retriever: Retriever) -> list[dict]:
    """Manifest + page counts (parsed files) + chunk counts (index)."""
    chunk_counts = Counter(c["doc_id"] for c in retriever.bm25.chunks)
    bundle_pages = load_json(cfg.path("data/deploy/doc_pages.json"))
    out = []
    for d in cfg.corpus.documents:
        parsed = cfg.path(cfg.ingest.paths.parsed_dir) / f"{d.doc_id}.jsonl"
        n_pages = sum(1 for _ in parsed.open()) if parsed.exists() else 0
        n_pages = n_pages or int(bundle_pages.get(d.doc_id, 0))
        if not n_pages:
            pages = [c["page_end"] for c in retriever.bm25.chunks if c["doc_id"] == d.doc_id]
            n_pages = max(pages) if pages else 0
        out.append(
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "company": d.company,
                "doc_type": d.doc_type,
                "fiscal_year": d.fiscal_year,
                "n_pages": n_pages,
                "n_chunks": chunk_counts.get(d.doc_id, 0),
                "source_url": d.source_url,
            }
        )
    return out


def ensure_index(cfg: AppConfig) -> None:
    """Build the default index from the deploy bundle if missing (e.g. a fresh Qdrant server)."""
    from finsight.index.build import bm25_path, build_index, load_chunks
    from finsight.index.vector_store import VectorStore

    strategy = cfg.retrieval.default_strategy
    bundle = cfg.path("data/deploy/chunks.jsonl.gz")
    store = VectorStore(cfg, strategy)
    have_dense = store.client.collection_exists(store.name)
    if have_dense and bm25_path(cfg, strategy).exists():
        return
    if not bundle.exists():
        return  # nothing to build from; Retriever will raise a clear error
    from finsight.index.build import load_precomputed

    chunks = load_chunks(cfg, strategy, bundle)
    emb = cfg.retrieval.embedder
    tag = emb.model + (":onnx" if emb.backend == "onnx" else "")
    vecs = None
    for name in ("vectors_lite.npz", "vectors.npz"):
        vecs = vecs if vecs is not None else load_precomputed(bundle.parent / name, chunks, tag)
    log.info(
        "index missing; building %s from %s (precomputed vectors: %s)",
        strategy,
        bundle,
        vecs is not None,
    )
    build_index(cfg, strategy, chunks=chunks, vectors=vecs)


def build_state(cfg: AppConfig, warmup: bool = True) -> AppState:
    """Load indexes and models once (lifespan)."""
    t = time.perf_counter()
    ensure_index(cfg)
    retriever = Retriever(cfg, cfg.retrieval.default_strategy)
    if warmup:
        retriever.warmup()
    llm: LLMClient | None
    try:
        llm = LLMClient(cfg)
        err = None
    except LLMUnavailableError as e:
        llm, err = None, str(e)
        log.warning("LLM unavailable (%s): serving in retrieval-only mode", e)
    state = AppState(
        cfg=cfg,
        retriever=retriever,
        answerer=Answerer(cfg, retriever, llm),
        llm=llm,
        llm_error=err,
        documents=document_infos(cfg, retriever),
        limiter=IPRateLimiter(cfg.env.rate_limit_per_min),
        page_cache_dir=cfg.path("data/page_cache"),
    )
    state.ready = True
    log.info(
        "startup complete",
        extra={
            "fields": {
                "startup_s": round(time.perf_counter() - t, 2),
                "llm": llm.provider_name if llm else None,
            }
        },
    )
    return state


def load_json(path: Path) -> dict:
    """Read JSON if present."""
    return json.loads(path.read_text()) if path.exists() else {}
