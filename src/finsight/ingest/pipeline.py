"""Ingestion pipeline CLI: parse PDFs -> data/parsed, chunk -> data/chunks."""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from finsight.config import AppConfig, get_config
from finsight.ingest.parse_pdf import parse_document
from finsight.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records as JSON lines (sorted keys -> deterministic files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file."""
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _parse_one(args: tuple[str, str, Path, Path, Any, Any]) -> tuple[str, int, int, float]:
    doc_id, pdf, out_pages, out_tables, parse_cfg, tables_cfg = args
    setup_logging()
    t = time.perf_counter()
    pages, tables = parse_document(pdf, doc_id, parse_cfg, tables_cfg)
    write_jsonl(out_pages, [p.to_json() for p in pages])
    write_jsonl(out_tables, [t.to_json() for t in tables])
    return doc_id, len(pages), len(tables), time.perf_counter() - t


def run_parse(cfg: AppConfig, only: list[str] | None = None, workers: int = 4) -> None:
    """Parse every manifest document into data/parsed/<doc_id>.jsonl (+ _tables.jsonl)."""
    parsed_dir = cfg.path(cfg.ingest.paths.parsed_dir)
    jobs = []
    for d in cfg.corpus.documents:
        if only and d.doc_id not in only:
            continue
        pdf = cfg.path(d.local_path)
        if not pdf.exists():
            log.error("missing %s (run `make download`)", pdf)
            continue
        jobs.append(
            (
                d.doc_id,
                str(pdf),
                parsed_dir / f"{d.doc_id}.jsonl",
                parsed_dir / f"{d.doc_id}_tables.jsonl",
                cfg.ingest.parse,
                cfg.ingest.tables,
            )
        )
    total_p = total_t = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for doc_id, n_pages, n_tables, secs in ex.map(_parse_one, jobs):
            total_p += n_pages
            total_t += n_tables
            log.info("parsed %-26s pages=%4d tables=%4d (%.1fs)", doc_id, n_pages, n_tables, secs)
    log.info("TOTAL pages=%d tables=%d", total_p, total_t)


def load_parsed(cfg: AppConfig, doc_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load parsed pages and tables for one document."""
    d = cfg.path(cfg.ingest.paths.parsed_dir)
    return read_jsonl(d / f"{doc_id}.jsonl"), read_jsonl(d / f"{doc_id}_tables.jsonl")


def run_chunk(cfg: AppConfig, strategy: str) -> None:
    """Chunk all parsed documents with a strategy (or 'all') -> data/chunks/<strategy>.jsonl."""
    from finsight.ingest.chunking import chunk_corpus

    names = list(cfg.ingest.chunking.strategies) if strategy == "all" else [strategy]
    for name in names:
        chunks = chunk_corpus(cfg, name)
        out = cfg.path(cfg.ingest.paths.chunks_dir) / f"{name}.jsonl"
        write_jsonl(out, [c.model_dump() for c in chunks])
        log.info("chunked %-20s -> %d chunks (%s)", name, len(chunks), out)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["parse", "chunk"], required=True)
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = get_config()
    setup_logging(cfg.env.log_level)
    if args.stage == "parse":
        run_parse(cfg, args.only, args.workers)
    else:
        run_chunk(cfg, args.strategy or cfg.retrieval.default_strategy)


if __name__ == "__main__":
    main()
