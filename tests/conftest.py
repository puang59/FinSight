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
