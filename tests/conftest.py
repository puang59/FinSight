"""Shared pytest fixtures: fixture PDFs, fixture config, temp index, FakeLLM, API client."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

os.environ["LLM_PROVIDER"] = "fake"

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "eval" / "fixtures"


@pytest.fixture(autouse=True)
def _no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never depend on real API keys."""
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "QDRANT_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "fake")


@pytest.fixture(scope="session")
def fixture_pdfs() -> dict[str, Path]:
    """doc_id -> path of the two synthetic fixture PDFs."""
    return {
        "acme_ar_fy2024": FIXTURES / "acme_ar_fy2024.pdf",
        "fixture_gold_circ": FIXTURES / "fixture_gold_circ.pdf",
    }


@pytest.fixture(scope="session")
def fixture_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A throwaway project root: real configs + the fixture corpus manifest."""
    root = tmp_path_factory.mktemp("proj")
    shutil.copytree(ROOT / "configs", root / "configs")
    shutil.copy(FIXTURES / "corpus.yaml", root / "configs" / "corpus.yaml")
    (root / "data" / "eval" / "fixtures").mkdir(parents=True)
    for pdf in FIXTURES.glob("*.pdf"):
        shutil.copy(pdf, root / "data" / "eval" / "fixtures" / pdf.name)
    return root


@pytest.fixture(scope="session")
def fixture_cfg(fixture_root: Path):  # noqa: ANN201
    """AppConfig pointing at the fixture root (embedded Qdrant under tmp)."""
    from finsight.config import load_config

    os.environ.pop("QDRANT_URL", None)
    return load_config(fixture_root)


@pytest.fixture(scope="session")
def fixture_chunks(fixture_cfg) -> list[dict]:
    """Parse + chunk (default strategy) the two fixture PDFs."""
    from finsight.ingest.chunking import chunk
    from finsight.ingest.parse_pdf import parse_document

    out: list[dict] = []
    params = fixture_cfg.ingest.chunking.strategies[fixture_cfg.retrieval.default_strategy]
    for doc in fixture_cfg.corpus.documents:
        pages, tables = parse_document(
            fixture_cfg.path(doc.local_path),
            doc.doc_id,
            fixture_cfg.ingest.parse,
            fixture_cfg.ingest.tables,
        )
        out.extend(
            c.model_dump()
            for c in chunk(doc, [p.to_json() for p in pages], [t.to_json() for t in tables], params)
        )
    return out


@pytest.fixture(scope="session")
def fixture_index(fixture_cfg, fixture_chunks):
    """Embedded-Qdrant + BM25 index over the fixture chunks (real bge models; cached by HF)."""
    from finsight.index.build import build_index

    return build_index(fixture_cfg, fixture_cfg.retrieval.default_strategy, chunks=fixture_chunks)


@pytest.fixture(scope="session")
def fixture_retriever(fixture_cfg, fixture_index):
    """Retriever over the fixture index."""
    from finsight.retrieval.retriever import Retriever

    return Retriever(fixture_cfg, fixture_cfg.retrieval.default_strategy)


@pytest.fixture(scope="session", autouse=True)
def _close_qdrant():
    """Close embedded Qdrant clients before interpreter shutdown."""
    yield
    from finsight.index.vector_store import close_clients

    close_clients()
