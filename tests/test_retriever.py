import pytest

from finsight.config import CorpusConfig, DocumentSpec
from finsight.retrieval.filters import extract_years, merge_filters, suggest_filters
from finsight.retrieval.retriever import MODES
from finsight.retrieval.types import Filters

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("mode", MODES)
def test_each_mode_returns_k_with_metadata(fixture_retriever, mode) -> None:
    res = fixture_retriever.search("What is the maximum LTV for gold loans?", mode=mode, k=3)
    assert 0 < len(res.results) <= 3
    for r in res.results:
        assert {"chunk_id", "doc_id", "page_start", "title", "display_text"} <= set(r.chunk)
    assert "total" in res.latency_ms


def test_rerank_mode_has_scores_and_debug(fixture_retriever) -> None:
    res = fixture_retriever.search("liquidity coverage ratio", mode="hybrid_rerank", k=3)
    assert res.top_rerank_score is not None and 0 <= res.top_rerank_score <= 1
    assert {"dense", "bm25", "fused", "rerank"} <= set(res.candidates)
    assert "rerank" in res.latency_ms


def test_filters_exclude_other_documents(fixture_retriever) -> None:
    f = Filters(doc_ids=["fixture_gold_circ"])
    for mode in MODES:
        res = fixture_retriever.search("net interest income", mode=mode, filters=f, k=5)
        assert all(r.chunk["doc_id"] == "fixture_gold_circ" for r in res.results)


def test_auto_filters_applied_only_when_enabled(fixture_retriever) -> None:
    q = "What was Acme Bank's gross NPA in FY2024?"
    off = fixture_retriever.search(q, mode="bm25", k=5)
    assert off.filters is None and off.suggested_filters.company == ["Acme Bank"]
    on = fixture_retriever.search(q, mode="bm25", k=5, auto_filters=True)
    assert on.filters.company == ["Acme Bank"]
    assert all(r.chunk["company"] == "Acme Bank" for r in on.results)


def test_unknown_mode_raises(fixture_retriever) -> None:
    with pytest.raises(ValueError):
        fixture_retriever.search("x", mode="magic")


def test_bge_query_prefix(fixture_retriever) -> None:
    e = fixture_retriever.embedder
    assert e.format_query("q").startswith("Represent this sentence")
    assert e.dim == 384


class TestFilterExtraction:
    pytestmark = []

    corpus = CorpusConfig(
        documents=[
            DocumentSpec(
                doc_id="h",
                title="t",
                company="HDFC Bank",
                aliases=["HDFC"],
                doc_type="annual_report",
                fiscal_year=2024,
                local_path="x.pdf",
            ),
            DocumentSpec(
                doc_id="i",
                title="t",
                company="ICICI Bank",
                aliases=["ICICI"],
                doc_type="annual_report",
                fiscal_year=2025,
                local_path="y.pdf",
            ),
        ]
    )

    def test_years(self) -> None:
        assert extract_years("NPA in FY2024 vs FY25") == [2024, 2025]
        assert extract_years("during 2023-24") == [2024]
        assert extract_years("fiscal 2025 results") == [2025]
        assert extract_years("in 2024") == [2024]

    def test_companies_and_suggestions(self) -> None:
        f = suggest_filters("Compare HDFC and ICICI Bank NPAs in 2023-24", self.corpus)
        assert f.company == ["HDFC Bank", "ICICI Bank"]
        assert f.fiscal_year == [2024]
        assert suggest_filters("hdfcx results 2031", self.corpus).is_empty()

    def test_merge(self) -> None:
        sug = Filters(company=["A"], fiscal_year=[2024])
        exp = Filters(fiscal_year=[2025])
        m = merge_filters(exp, sug)
        assert m.company == ["A"] and m.fiscal_year == [2025]
        assert merge_filters(None, sug) == sug
        assert merge_filters(exp, None) == exp


def test_rerank_rrf_fusion_mode(fixture_cfg, fixture_index) -> None:
    from finsight.retrieval.retriever import Retriever

    cfg = fixture_cfg.model_copy(deep=True)
    cfg.retrieval.reranker.fusion = "rrf"
    r = Retriever(cfg, cfg.retrieval.default_strategy)
    res = r.search("liquidity coverage ratio", mode="hybrid_rerank", k=3)
    assert 0 < len(res.results) <= 3
    assert all("rerank_sigmoid" in x.extra for x in res.results)
    assert res.results[0].source == "rrf" and res.top_rerank_score is not None
