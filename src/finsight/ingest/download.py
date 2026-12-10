"""Download the corpus PDFs listed in configs/corpus.yaml (idempotent, checksummed)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import pymupdf
import requests
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from finsight.config import AppConfig, DocumentSpec, get_config
from finsight.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> bool:
    """True if the file starts with %PDF and opens in PyMuPDF with ≥1 page."""
    try:
        with path.open("rb") as f:
            if f.read(5) != b"%PDF-":
                return False
        with pymupdf.open(path) as doc:
            return doc.page_count > 0
    except Exception:  # noqa: BLE001
        return False


def _fetch(url: str, dest: Path, cfg: AppConfig) -> None:
    dl = cfg.ingest.download

    @retry(
        stop=stop_after_attempt(dl.retries),
        wait=wait_exponential_jitter(initial=2, max=20),
        reraise=True,
    )
    def _go() -> None:
        headers = {
            "User-Agent": dl.user_agent,
            "Accept": "application/pdf,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        with requests.get(url, headers=headers, timeout=dl.timeout_s, stream=True) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            size = 0
            with tmp.open("wb") as f:
                for block in r.iter_content(1 << 16):
                    size += len(block)
                    if size > dl.max_file_mb * 1_000_000:
                        raise ValueError(f"file exceeds {dl.max_file_mb} MB")
                    f.write(block)
            tmp.replace(dest)

    _go()


def download_document(doc: DocumentSpec, cfg: AppConfig) -> tuple[str, str]:
    """Download one document if missing/invalid; returns (status, detail)."""
    dest = cfg.path(doc.local_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and is_valid_pdf(dest):
        return "skipped", "already present"
    try:
        _fetch(doc.source_url, dest, cfg)
    except Exception as e:  # noqa: BLE001
        log.error("download failed for %s: %s", doc.doc_id, e)
        return "failed", str(e)[:80]
    if not is_valid_pdf(dest):
        dest.unlink(missing_ok=True)
        return "failed", "not a valid PDF (blocked or HTML page?)"
    return "downloaded", f"{dest.stat().st_size / 1e6:.1f} MB"


def main() -> None:
    """CLI: download all documents, write checksums, print a summary table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", help="doc_ids to download")
    args = ap.parse_args()
    cfg = get_config()
    setup_logging(cfg.env.log_level)
    checksum_path = cfg.path(cfg.ingest.paths.checksums_file)
    checksums: dict[str, str] = (
        json.loads(checksum_path.read_text()) if checksum_path.exists() else {}
    )
    rows = []
    for i, doc in enumerate(cfg.corpus.documents):
        if args.only and doc.doc_id not in args.only:
            continue
        status, detail = download_document(doc, cfg)
        dest = cfg.path(doc.local_path)
        pages = 0
        if dest.exists() and status != "failed":
            checksums[doc.doc_id] = sha256_file(dest)
            with pymupdf.open(dest) as d:
                pages = d.page_count
        rows.append((doc.doc_id, status, pages, detail))
        if status == "downloaded" and i < len(cfg.corpus.documents) - 1:
            time.sleep(cfg.ingest.download.delay_s)
    checksum_path.write_text(json.dumps(checksums, indent=2, sort_keys=True))
    width = max(len(r[0]) for r in rows) if rows else 10
    lines = [f"{'doc_id':<{width}}  {'status':<10}  {'pages':>5}  detail"]
    lines += [f"{r[0]:<{width}}  {r[1]:<10}  {r[2]:>5}  {r[3]}" for r in rows]
    log.info("download summary\n%s", "\n".join(lines))
    log.info("total pages: %d", sum(r[2] for r in rows))


if __name__ == "__main__":
    main()
