from finsight.config import load_config


def test_config_loads() -> None:
    cfg = load_config()
    assert cfg.retrieval.fusion.rrf_k == 60
    assert cfg.llm.provider == "fake"
    assert "structure_512" in cfg.ingest.chunking.strategies
    assert cfg.path("data").is_absolute()
