from finsight.ingest.parse_pdf import (
    Block,
    Line,
    SectionTracker,
    despace,
    find_repeated_lines,
    parse_document,
    reading_order,
)
from finsight.utils.text import clean_text, dehyphenate, is_page_number


def _parse(cfg, path, doc_id):
    return parse_document(path, doc_id, cfg.ingest.parse, cfg.ingest.tables)


def test_pages_are_one_indexed_and_complete(fixture_cfg, fixture_pdfs) -> None:
    import pymupdf

    pdf = fixture_pdfs["acme_ar_fy2024"]
    pages, _ = _parse(fixture_cfg, pdf, "acme_ar_fy2024")
    with pymupdf.open(pdf) as d:
        assert [p.page for p in pages] == list(range(1, d.page_count + 1))


def test_headers_footers_and_page_numbers_removed(fixture_cfg, fixture_pdfs) -> None:
    pages, _ = _parse(fixture_cfg, fixture_pdfs["acme_ar_fy2024"], "acme_ar_fy2024")
    for p in pages:
        assert "Acme Bank Annual Report 2023-24" not in p.text
        assert not any(is_page_number(line) for line in p.text.splitlines() if line.strip())


def test_headings_and_section_path(fixture_cfg, fixture_pdfs) -> None:
    pages, _ = _parse(fixture_cfg, fixture_pdfs["acme_ar_fy2024"], "acme_ar_fy2024")
    assert "RISK MANAGEMENT" in pages[2].headings
    sections = {b["section"] for b in pages[2].blocks}
    assert "RISK MANAGEMENT > Liquidity Risk" in sections


def test_table_text_not_duplicated_in_page_text(fixture_cfg, fixture_pdfs) -> None:
    pages, tables = _parse(fixture_cfg, fixture_pdfs["acme_ar_fy2024"], "acme_ar_fy2024")
    assert tables and tables[0].page == 2
    assert "11,204.75" in tables[0].markdown
    assert "11,204.75" not in pages[1].text
    assert pages[1].has_tables


def test_dehyphenation() -> None:
    assert dehyphenate("bulk depo-\nsits") == "bulk deposits"
    assert dehyphenate("Tier-1 capital") == "Tier-1 capital"
    assert clean_text("finan-\ncial   results") == "financial results"


def test_rupee_glyph_mapping() -> None:
    assert clean_text("` in million") == "₹ in million"


def test_page_number_detection() -> None:
    assert is_page_number("12") and is_page_number("Page 3 of 10")
    assert not is_page_number("2024 results")


def test_despace_letter_spaced_headings() -> None:
    assert despace("S H A R E H O L D E R  I N F O R M A T I O N") == "SHAREHOLDER INFORMATION"
    assert despace("Net interest income") == "Net interest income"


def test_repeated_lines_detected_on_alternating_pages(fixture_cfg) -> None:
    def page(with_head: bool) -> tuple[float, list[Block]]:
        lines = [Line("Body text unique", 10, False, (50, 300, 300, 310))]
        if with_head:
            lines.append(Line("Statutory Reports", 8, False, (269, 30, 339, 40)))
        return 800.0, [Block(lines, (50, 30, 340, 310))]

    pages = [page(i % 2 == 1) for i in range(10)]
    rep = find_repeated_lines(pages, fixture_cfg.ingest.parse)
    assert any(sig == "statutory reports" for _, sig in rep)


def test_reading_order_two_columns() -> None:
    left2 = Block([Line("L2", 10, False, (50, 400, 250, 410))], (50, 400, 250, 410))
    right1 = Block([Line("R1", 10, False, (320, 100, 540, 110))], (320, 100, 540, 110))
    left1 = Block([Line("L1", 10, False, (50, 100, 250, 110))], (50, 100, 250, 110))
    order = [b.text for b in reading_order([right1, left2, left1], 595)]
    assert order == ["L1", "L2", "R1"]


def test_section_tracker_pops_same_level() -> None:
    t = SectionTracker(3)
    t.push(16, "A")
    t.push(13, "B")
    t.push(13, "C")
    assert t.path == "A > C"
    t.push(16, "D")
    assert t.path == "D"
