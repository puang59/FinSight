import pytest

from finsight.generation.citations import (
    best_snippet,
    citation_coverage,
    parse_markers,
    strip_invalid,
    validate_citations,
)


def src(i: int, text: str, page: int = 1) -> dict:
    return {
        "chunk_id": f"d:p{page}:{i}",
        "doc_id": "d",
        "title": "Doc",
        "page_start": page,
        "page_end": page,
        "display_text": text,
    }


def test_parse_markers() -> None:
    assert parse_markers("A [S1][S3]. B [S2, S1]. C [S4;S5]") == ["S1", "S3", "S2", "S4", "S5"]
    assert parse_markers("no citations") == []


def test_invalid_ids_stripped_and_flagged() -> None:
    sources = {"S1": src(1, "NIM was 4.32% in fiscal 2025.")}
    rep = validate_citations("NIM was 4.32% in fiscal 2025 [S1][S7].", sources, {"S1": 0.9})
    assert rep.invalid_ids == ["S7"]
    assert "[S7]" not in rep.answer and "[S1]" in rep.answer
    assert rep.citations[0]["page"] == 1 and rep.citations[0]["score"] == pytest.approx(0.9)
    assert strip_invalid("x [S9].", {"S1"}) == "x."


def test_snippet_selection_prefers_overlapping_sentence() -> None:
    text = (
        "The Bank opened branches. Net interest margin decreased from 4.53% to 4.32%. "
        "Employees were trained."
    )
    snip = best_snippet(text, ["NIM fell to 4.32% [S1]"], max_sentences=1)
    assert "4.32%" in snip


def test_snippet_from_table_rows() -> None:
    table = (
        "| Particulars | FY24 | FY25 |\n| --- | --- | --- |\n"
        "| Net profit | 10 | 12 |\n| EPS | 1 | 2 |"
    )
    assert "Net profit" in best_snippet(table, ["Net profit was 12 [S1]"], max_sentences=1)


def test_coverage() -> None:
    assert citation_coverage("Profit was 12 crore [S1]. NPA was 1.2% [S2].") == 1.0
    assert citation_coverage("Profit was 12 crore [S1]. NPA was 1.2%.") == 0.5
    assert citation_coverage("i cannot say.") == 1.0


def test_cited_page_contains_snippet(fixture_chunks) -> None:
    """Pitfall guard: the page we cite must actually contain the snippet text."""
    import pymupdf

    from finsight.config import load_config  # noqa: F401

    chunk = next(c for c in fixture_chunks if "118.6%" in c["display_text"])
    rep = validate_citations("LCR averaged 118.6% [S1].", {"S1": chunk})
    cit = rep.citations[0]
    from tests.conftest import FIXTURES

    with pymupdf.open(FIXTURES / f"{cit['doc_id']}.pdf") as d:
        page_text = " ".join(d[cit["page"] - 1].get_text().split())
    assert "118.6%" in cit["snippet"]
    assert "118.6%" in page_text


def test_fullwidth_brackets_normalized() -> None:
    sources = {"S1": src(1, "Employees were 130,957 at March 31, 2025.")}
    rep = validate_citations("Staff fell to 130,957 employees【S1】. Also ［S1］", sources)
    assert rep.cited_ids == ["S1"] and "[S1]" in rep.answer and "【" not in rep.answer
    assert " " not in rep.answer


def test_page_of_two_page_chunk() -> None:
    from finsight.generation.citations import page_of

    c = src(1, "Alpha line on page four.\n\nNet profit was 44,109 crore in FY23.", page=4)
    c["page_end"] = 5
    c["page_offsets"] = [[0, 4], [26, 5]]
    rep = validate_citations("Net profit was 44,109 crore [S1].", {"S1": c})
    assert rep.citations[0]["page"] == 5 and rep.citations[0]["page_start"] == 4
    assert page_of({**c, "page_offsets": []}, "anything") == 4
