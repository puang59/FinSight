"""Build the dense (Qdrant) and sparse (BM25) indexes for a chunking strategy."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from finsight.config import AppConfig, get_config
from finsight.index.bm25_store import BM25Store
from finsight.index.embedder import Embedder
from finsight.index.vector_store import VectorStore
from finsight.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)


def index_dir(cfg: AppConfig, strategy: str) -> Path:
    """data/index/<strategy>/."""
    return cfg.path(cfg.retrieval.index.index_dir) / strategy


def bm25_path(cfg: AppConfig, strategy: str) -> Path:
    """Path of the pickled BM25 index for a strategy."""
    return index_dir(cfg, strategy) / "bm25.pkl"


def _git_sha(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except OSError:  # pragma: no cover
        return "unknown"


def load_chunks(
    cfg: AppConfig, strategy: str, chunks_file: str | Path | None = None
) -> list[dict[str, Any]]:
    """Read data/chunks/<strategy>.jsonl, or an explicit (optionally .gz) chunks file."""
    path = (
        cfg.path(chunks_file)
        if chunks_file
        else (cfg.path(cfg.ingest.paths.chunks_dir) / f"{strategy}.jsonl")
    )
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_precomputed(path: Path, chunks: list[dict[str, Any]], model_tag: str) -> np.ndarray | None:
    """Vectors from a bundle .npz if it matches these chunks and embedder; else None."""
    if not path.exists():
        return None
    data = np.load(path)
    ids = [str(x) for x in data["chunk_ids"]]
    if ids != [c["chunk_id"] for c in chunks] or str(data["model"]) != model_tag:
        log.warning("precomputed vectors in %s do not match; re-embedding", path)
        return None
    return data["vectors"].astype(np.float32)


def build_index(
    cfg: AppConfig,
    strategy: str,
    chunks: list[dict[str, Any]] | None = None,
    model: str | None = None,
    sparse: bool = True,
    vectors: np.ndarray | None = None,
) -> dict[str, Any]:
    """Embed (or use precomputed `vectors`) + upsert into Qdrant, build BM25; returns manifest."""
    t0 = time.perf_counter()
    chunks = chunks if chunks is not None else load_chunks(cfg, strategy)
    emb_cfg = cfg.retrieval.embedder.model_copy(update={"model": model} if model else {})
    embedder = Embedder(emb_cfg, str(cfg.path(emb_cfg.cache_dir)))
    if vectors is None:
        vectors = embedder.embed_passages(
            [c["text"] for c in chunks], show_progress=len(chunks) > 500
        )
    store = VectorStore(cfg, strategy, emb_cfg.model)
    store.ensure(int(vectors.shape[1]))
    store.upsert(chunks, vectors)
    if store.count() != len(chunks):  # stale points from an older chunking run
        log.info("collection %s has stale points; recreating", store.name)
        store.ensure(int(vectors.shape[1]), recreate=True)
        store.upsert(chunks, vectors)
    if sparse:
        bm25 = BM25Store(cfg.retrieval.bm25)
        bm25.build(chunks)
        bm25.save(bm25_path(cfg, strategy))
    checksums_file = cfg.path(cfg.ingest.paths.checksums_file)
    checksums = json.loads(checksums_file.read_text()) if checksums_file.exists() else {}
    manifest = {
        "strategy": strategy,
        "embedder": emb_cfg.model,
        "collection": store.name,
        "n_chunks": len(chunks),
        "n_points": store.count(),
        "build_seconds": round(time.perf_counter() - t0, 1),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus_checksums": checksums,
        "git_sha": _git_sha(cfg.root),
    }
    out = index_dir(cfg, strategy)
    out.mkdir(parents=True, exist_ok=True)
    name = "manifest.json" if not model else f"manifest_{store.name}.json"
    (out / name).write_text(json.dumps(manifest, indent=2))
    log.info(
        "indexed %s: %d chunks -> %s (%.1fs)",
        strategy,
        len(chunks),
        store.name,
        manifest["build_seconds"],
    )
    return manifest


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategy", default=None, help="strategy name or 'all'")
    ap.add_argument("--model", default=None, help="override embedder model (ablation)")
    ap.add_argument("--chunks-file", default=None, help="explicit chunks .jsonl[.gz] (deploy)")
    args = ap.parse_args()
    cfg = get_config()
    setup_logging(cfg.env.log_level)
    strategy = args.strategy or cfg.retrieval.default_strategy
    names = list(cfg.ingest.chunking.strategies) if strategy == "all" else [strategy]
    for name in names:
        chunks = load_chunks(cfg, name, args.chunks_file) if args.chunks_file else None
        build_index(cfg, name, chunks=chunks, model=args.model, sparse=args.model is None)


if __name__ == "__main__":
    main()
