"""Typed configuration: YAML files in configs/ + environment variables (.env)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_root() -> Path:
    """Return the project root (FINSIGHT_ROOT env, else the nearest parent holding configs/)."""
    env = os.environ.get("FINSIGHT_ROOT")
    if env:
        return Path(env).resolve()
    for start in (Path.cwd(), Path(__file__).resolve()):
        for p in (start, *start.parents):
            if (p / "configs" / "retrieval.yaml").exists():
                return p
    return Path.cwd()


# ----------------------------------------------------------------------------- env
class EnvSettings(BaseSettings):
    """Secrets and deployment knobs read from the environment / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str | None = None
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    anthropic_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    qdrant_url: str | None = None
    qdrant_path: str | None = None
    log_level: str = "INFO"
    log_questions: bool = False
    cors_origins: str = "*"
    admin_token: str | None = None
    rate_limit_per_min: int = 10
    finsight_corpus_file: str | None = None
    finsight_strategy: str | None = None
    finsight_device: str | None = None
    finsight_profile: str | None = None  # e.g. "lite" -> configs/profiles/lite.yaml overrides
    llm_use_cache: bool | None = None  # replay cached responses for identical prompts


# -------------------------------------------------------------------------- corpus
class DocumentSpec(BaseModel):
    """One document in the corpus manifest."""

    doc_id: str
    title: str
    company: str
    doc_type: Literal["annual_report", "regulatory_circular", "loan_agreement"]
    fiscal_year: int | None = None
    jurisdiction: str = "IN"
    source_url: str = ""
    local_path: str
    license_note: str = ""
    aliases: list[str] = Field(default_factory=list)


class CorpusConfig(BaseModel):
    """The document manifest."""

    documents: list[DocumentSpec]

    def by_id(self) -> dict[str, DocumentSpec]:
        """Map doc_id -> spec."""
        return {d.doc_id: d for d in self.documents}


# -------------------------------------------------------------------------- ingest
class IngestPaths(BaseModel):
    raw_dir: str
    parsed_dir: str
    chunks_dir: str
    checksums_file: str


class DownloadConfig(BaseModel):
    user_agent: str
    delay_s: float = 1.0
    retries: int = 3
    timeout_s: int = 60
    max_file_mb: int = 60


class ParseConfig(BaseModel):
    header_footer_band: float = 0.08
    header_footer_min_ratio: float = 0.5
    heading_size_ratio: float = 1.15
    heading_max_chars: int = 120
    caps_heading_max_words: int = 10
    scanned_min_chars: int = 40
    max_section_depth: int = 3


class TablesConfig(BaseModel):
    engine: Literal["pymupdf", "pdfplumber"] = "pymupdf"
    min_rows: int = 2
    min_cols: int = 2
    min_filled_ratio: float = 0.3
    bbox_overlap_remove: float = 0.6
    max_rows_per_chunk: int = 25


class StrategyConfig(BaseModel):
    method: Literal["fixed", "recursive", "structure"]
    max_tokens: int
    overlap: int = 0
    min_tokens: int = 0
    contextual_header: bool = True


class ChunkingConfig(BaseModel):
    strategies: dict[str, StrategyConfig]


class IngestConfig(BaseModel):
    paths: IngestPaths
    download: DownloadConfig
    parse: ParseConfig
    tables: TablesConfig
    tokenizer: str = "cl100k_base"
    chunking: ChunkingConfig


# ----------------------------------------------------------------------- retrieval
class IndexConfig(BaseModel):
    index_dir: str
    collection_prefix: str = "finsight"
    upsert_batch: int = 256


class EmbedderConfig(BaseModel):
    model: str
    batch_size: int = 32
    normalize: bool = True
    cache_dir: str = ".cache/embeddings"
    device: str = "cpu"
    backend: Literal["torch", "onnx"] = "torch"  # onnx = fastembed (torch-free, for small hosts)
    query_prefixes: dict[str, str] = Field(default_factory=dict)


class BM25Config(BaseModel):
    k1: float = 1.5
    b: float = 0.75
    stemming: bool = False
    remove_stopwords: bool = True


class FusionConfig(BaseModel):
    rrf_k: int = 60
    weights: list[float] = Field(default_factory=lambda: [1.0, 1.0])


class RerankerConfig(BaseModel):
    model: str
    fallback_model: str | None = None
    fusion: Literal["replace", "rrf"] = "replace"  # rrf: rerank list is a 3rd RRF vote
    backend: Literal["torch", "onnx"] = "torch"
    batch_size: int = 16
    max_length: int = 512


class GuardrailConfig(BaseModel):
    abstain_threshold: float = 0.05
    max_question_chars: int = 500
    ungrounded_action: Literal["retry", "abstain"] = "retry"


class RetrievalConfig(BaseModel):
    default_strategy: str
    default_mode: str = "hybrid_rerank"
    index: IndexConfig
    embedder: EmbedderConfig
    bm25: BM25Config
    fusion: FusionConfig
    reranker: RerankerConfig
    k_candidates: int = 30
    rerank_top_n: int = 30
    top_k_final: int = 5
    guardrails: GuardrailConfig


# ----------------------------------------------------------------------------- llm
class PromptFiles(BaseModel):
    dir: str
    system: str
    user: str
    naive_system: str
    query_rewrite: str


class LLMConfig(BaseModel):
    provider: str
    max_tokens: int = 700
    effort: str = "low"
    timeout_s: int = 60
    max_retries: int = 5
    requests_per_minute: int = 25
    tokens_per_minute: int = 0
    cache_dir: str = ".cache/llm"
    use_cache: bool = False
    models: dict[str, str]
    judge_models: dict[str, str] = Field(default_factory=dict)
    prices: dict[str, list[float]] = Field(default_factory=dict)
    prompts: PromptFiles

    @property
    def model(self) -> str:
        """Model name for the active provider."""
        return self.models.get(self.provider, "unknown")


# -------------------------------------------------------------------------- root
class AppConfig(BaseModel):
    """Everything, resolved against the project root."""

    root: Path
    env: EnvSettings
    corpus: CorpusConfig
    ingest: IngestConfig
    retrieval: RetrievalConfig
    llm: LLMConfig

    model_config = {"arbitrary_types_allowed": True}

    def path(self, rel: str | Path) -> Path:
        """Resolve a (possibly relative) path against the project root."""
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    @property
    def qdrant_path(self) -> Path:
        """Embedded-mode Qdrant storage folder."""
        return self.path(self.env.qdrant_path or f"{self.retrieval.index.index_dir}/qdrant")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay `over` onto `base` (profiles)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def load_config(root: Path | None = None) -> AppConfig:
    """Load and validate all config files (no caching)."""
    root = root or find_root()
    env = EnvSettings(_env_file=root / ".env")  # type: ignore[call-arg]
    cfg_dir = root / "configs"
    corpus_file = Path(env.finsight_corpus_file) if env.finsight_corpus_file else None
    corpus_path = (
        (corpus_file if corpus_file.is_absolute() else root / corpus_file)
        if corpus_file
        else cfg_dir / "corpus.yaml"
    )
    profile = (
        _load_yaml(cfg_dir / "profiles" / f"{env.finsight_profile}.yaml")
        if (env.finsight_profile)
        else {}
    )
    llm = LLMConfig(**_deep_merge(_load_yaml(cfg_dir / "llm.yaml"), profile.get("llm", {})))
    if env.llm_provider:
        llm.provider = env.llm_provider
    if env.llm_use_cache is not None:
        llm.use_cache = env.llm_use_cache
    retrieval = RetrievalConfig(
        **_deep_merge(_load_yaml(cfg_dir / "retrieval.yaml"), profile.get("retrieval", {}))
    )
    if env.finsight_strategy:
        retrieval.default_strategy = env.finsight_strategy
    if env.finsight_device:
        retrieval.embedder.device = env.finsight_device
    return AppConfig(
        root=root,
        env=env,
        corpus=CorpusConfig(**_load_yaml(corpus_path)),
        ingest=IngestConfig(**_load_yaml(cfg_dir / "ingest.yaml")),
        retrieval=retrieval,
        llm=llm,
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Cached global config."""
    return load_config()
