from finsight.config import BM25Config
from finsight.index.bm25_store import BM25Store, light_stem, tokenize
from finsight.retrieval.types import Filters


def test_tokenizer_keeps_numbers_and_finance_terms() -> None:
    toks = tokenize("CET1 ratio rose to 15.32% and Tier-1 capital was Rs. 11,204.75 crore")
    assert "cet1" in toks
    assert "15.32" in toks
    assert "11204.75" in toks
    assert "tier-1" in toks and "tier" in toks
    assert "and" not in toks and "to" not in toks


def test_tokenizer_npa_and_stopwords_toggle() -> None:
    assert "npa" in tokenize("Gross NPA ratio")
    assert "the" in tokenize("the NPA", remove_stopwords=False)


def test_light_stem() -> None:
    assert light_stem("loans") == "loan"
    assert light_stem("policies") == "policy"
    assert light_stem("2024") == "2024"


def _chunks():
    return [
        {
            "chunk_id": "a:p1:0",
            "doc_id": "a",
            "company": "A",
            "fiscal_year": 2024,
            "doc_type": "annual_report",
            "text": "The CET1 ratio was 15.32 percent at year end.",
        },
        {
            "chunk_id": "b:p1:0",
            "doc_id": "b",
            "company": "B",
            "fiscal_year": 2025,
            "doc_type": "annual_report",
            "text": "Liquidity coverage ratio averaged 118.6 percent.",
        },
        {
            "chunk_id": "c:p1:0",
            "doc_id": "c",
            "company": "C",
            "fiscal_year": 2025,
            "doc_type": "regulatory_circular",
            "text": "Gold loans LTV shall not exceed 75 per cent.",
        },
    ]


def test_exact_term_query_ranks_right_chunk_first(tmp_path) -> None:
    store = BM25Store(BM25Config())
    store.build(_chunks())
    assert store.search("CET1 ratio", 3)[0][0]["chunk_id"] == "a:p1:0"
    assert store.search("118.6", 3)[0][0]["chunk_id"] == "b:p1:0"
    store.save(tmp_path / "bm25.pkl")
    loaded = BM25Store.load(tmp_path / "bm25.pkl")
    assert loaded.search("LTV gold", 1)[0][0]["chunk_id"] == "c:p1:0"
    assert loaded.get("b:p1:0")["company"] == "B"


def test_filters_applied_before_topk() -> None:
    store = BM25Store(BM25Config())
    store.build(_chunks())
    res = store.search("ratio percent", 3, Filters(doc_ids=["b"]))
    assert [r[0]["doc_id"] for r in res] == ["b"]
    assert store.search("", 3) == []
