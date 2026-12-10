import pytest

from finsight.config import StrategyConfig
from finsight.ingest.chunking import chunk, token_windows
from finsight.ingest.parse_pdf import parse_document
from finsight.utils.text import count_tokens


@pytest.fixture(scope="module")
def parsed(fixture_cfg, fixture_pdfs):
    doc = fixture_cfg.corpus.by_id()["acme_ar_fy2024"]
    pages, tables = parse_document(
        fixture_pdfs["acme_ar_fy2024"],
        doc.doc_id,
        fixture_cfg.ingest.parse,
        fixture_cfg.ingest.tables,
    )
    return doc, [p.to_json() for p in pages], [t.to_json() for t in tables]


@pytest.mark.parametrize("name", ["fixed_256", "fixed_512", "recursive_512", "structure_512"])
def test_no_chunk_over_max_and_valid_pages(fixture_cfg, parsed, name) -> None:
    doc, pages, tables = parsed
    params = fixture_cfg.ingest.chunking.strategies[name]
    chunks = chunk(doc, pages, tables, params)
    assert chunks
    for c in chunks:
        assert c.n_tokens <= params.max_tokens
        assert count_tokens(c.text) == c.n_tokens
        assert 1 <= c.page_start <= c.page_end <= c.page_start + 1 <= len(pages) + 1
        assert c.doc_id == doc.doc_id and c.title == doc.title


def test_tiny_budget_still_respected(parsed) -> None:
    doc, pages, tables = parsed
    params = StrategyConfig(method="structure", max_tokens=60, min_tokens=10)
    for c in chunk(doc, pages, tables, params):
        assert c.n_tokens <= 60


def test_deterministic_ids(fixture_cfg, parsed) -> None:
    doc, pages, tables = parsed
    params = fixture_cfg.ingest.chunking.strategies["structure_512"]
    a = [c.model_dump() for c in chunk(doc, pages, tables, params)]
    b = [c.model_dump() for c in chunk(doc, pages, tables, params)]
    assert a == b
    ids = [c["chunk_id"] for c in a]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("acme_ar_fy2024:p") for i in ids)


def test_tables_are_own_chunks_under_structure(fixture_cfg, parsed) -> None:
    doc, pages, tables = parsed
    params = fixture_cfg.ingest.chunking.strategies["structure_512"]
    chunks = chunk(doc, pages, tables, params)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == len(tables) == 1
    assert "| Net profit (Rs. crore) | 3,150.10 | 3,904.62 |" in table_chunks[0].text
    text_chunks = [c for c in chunks if c.chunk_type == "text"]
    assert not any("3,904.62" in c.text for c in text_chunks)


def test_contextual_header_only_in_text(fixture_cfg, parsed) -> None:
    doc, pages, tables = parsed
    params = fixture_cfg.ingest.chunking.strategies["structure_512"]
    c = chunk(doc, pages, tables, params)[0]
    assert c.text.startswith(f"[{doc.title} |")
    assert not c.display_text.startswith("[")
    nohdr = params.model_copy(update={"contextual_header": False})
    c2 = chunk(doc, pages, tables, nohdr)[0]
    assert c2.text == c2.display_text


def test_token_windows_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(300))
    wins = token_windows(text, 100, 20, "cl100k_base")
    assert len(wins) > 1
    assert all(count_tokens(w) <= 100 for w in wins)


def test_page_offsets_for_multi_page_chunks(fixture_cfg) -> None:
    doc = fixture_cfg.corpus.by_id()["acme_ar_fy2024"]
    pages = [
        {
            "page": 1,
            "text": "",
            "section_path": "S",
            "blocks": [
                {"kind": "para", "text": "First page paragraph about deposits.", "section": "S"}
            ],
        },
        {
            "page": 2,
            "text": "",
            "section_path": "S",
            "blocks": [
                {"kind": "para", "text": "Second page paragraph about NPAs.", "section": "S"}
            ],
        },
    ]
    params = StrategyConfig(method="recursive", max_tokens=200, min_tokens=0)
    (c,) = chunk(doc, pages, [], params)
    assert (c.page_start, c.page_end) == (1, 2)
    assert c.page_offsets[0] == [0, 1] and c.page_offsets[1][1] == 2
    assert c.display_text[c.page_offsets[1][0] :].startswith("Second page")
