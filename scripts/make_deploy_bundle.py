"""Build the deploy bundle the Docker image indexes at build time.

data/deploy/{corpus.yaml, chunks.jsonl.gz, doc_pages.json}
  python scripts/make_deploy_bundle.py              # real corpus (needs `make ingest` first)
  python scripts/make_deploy_bundle.py --fixtures   # 2 synthetic fixture PDFs (CI smoke build)
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finsight.config import load_config  # noqa: E402
from finsight.ingest.chunking import chunk  # noqa: E402
from finsight.ingest.parse_pdf import parse_document  # noqa: E402


def main() -> None:
    """Write the bundle."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "deploy"))
    args = ap.parse_args()
    cfg = load_config(ROOT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    strategy = cfg.retrieval.default_strategy
    if args.fixtures:
        fx = ROOT / "data" / "eval" / "fixtures"
        shutil.copy(fx / "corpus.yaml", out / "corpus.yaml")
        import yaml

        from finsight.config import CorpusConfig

        corpus = CorpusConfig(**yaml.safe_load((fx / "corpus.yaml").read_text()))
        params = cfg.ingest.chunking.strategies[strategy]
        chunks, pages_n = [], {}
        for d in corpus.documents:
            pages, tables = parse_document(
                ROOT / d.local_path, d.doc_id, cfg.ingest.parse, cfg.ingest.tables
            )
            pages_n[d.doc_id] = len(pages)
            chunks += [
                c.model_dump()
                for c in chunk(
                    d, [p.to_json() for p in pages], [t.to_json() for t in tables], params
                )
            ]
    else:
        shutil.copy(ROOT / "configs" / "corpus.yaml", out / "corpus.yaml")
        src = cfg.path(cfg.ingest.paths.chunks_dir) / f"{strategy}.jsonl"
        chunks = [json.loads(line) for line in src.open() if line.strip()]
        pages_n = {}
        for d in cfg.corpus.documents:
            p = cfg.path(cfg.ingest.paths.parsed_dir) / f"{d.doc_id}.jsonl"
            pages_n[d.doc_id] = sum(1 for _ in p.open()) if p.exists() else 0
    with gzip.open(out / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "doc_pages.json").write_text(json.dumps(pages_n, indent=2) + "\n")
    (out / "bundle.json").write_text(
        json.dumps(
            {"strategy": strategy, "n_chunks": len(chunks), "fixtures": args.fixtures}, indent=2
        )
    )
    print(f"bundle: {len(chunks)} chunks ({strategy}) -> {out}")


if __name__ == "__main__":
    main()
