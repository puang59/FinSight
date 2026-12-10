from finsight.config import TablesConfig
from finsight.ingest.tables import (
    clean_cell,
    find_caption,
    is_valid_table,
    normalize_grid,
    overlap_fraction,
    split_rows,
    to_markdown,
)


def test_markdown_shape() -> None:
    md = to_markdown(["A", "B"], [["1", "2"], ["3", "4"]])
    lines = md.splitlines()
    assert lines[0] == "| A | B |"
    assert lines[1] == "| --- | --- |"
    assert len(lines) == 4
    assert all(line.count("|") == 3 for line in lines)


def test_parentheses_negatives_preserved() -> None:
    header, rows = normalize_grid([["Item", "FY24"], ["Deductions", "(1,770.62)"]])
    assert rows[0][1] == "(1,770.62)"
    assert "(1,770.62)" in to_markdown(header, rows)


def test_merged_header_forward_fill_and_empty_columns_dropped() -> None:
    header, rows = normalize_grid(
        [["Particulars", "Year ended 2024", None, ""], ["Revenue", "10", "20", None]]
    )
    assert header == ["Particulars", "Year ended 2024", "Year ended 2024"]
    assert rows == [["Revenue", "10", "20"]]


def test_large_table_split_repeats_header() -> None:
    header = ["Name", "Value"]
    rows = [[f"r{i}", str(i)] for i in range(55)]
    parts = split_rows(header, rows, 25)
    assert len(parts) == 3
    assert all(p.splitlines()[0] == "| Name | Value |" for p in parts)
    assert sum(len(p.splitlines()) - 2 for p in parts) == 55


def test_clean_cell() -> None:
    assert clean_cell(None) == ""
    assert clean_cell("Net\ninterest") == "Net interest"
    assert clean_cell("a|b") == "a\\|b"


def test_validity_filters() -> None:
    cfg = TablesConfig()
    assert is_valid_table(["A", "B"], [["1", "2"]], cfg)
    assert not is_valid_table(["A"], [["1"]], cfg)
    assert not is_valid_table(["A", ""], [["", ""], ["", ""], ["", ""]], cfg)


def test_overlap_and_caption() -> None:
    assert overlap_fraction((0, 0, 10, 10), (0, 0, 20, 20)) == 1.0
    assert overlap_fraction((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    lines = [((50, 80, 200, 90), "Table 3: Key ratios"), ((50, 500, 200, 510), "below")]
    assert find_caption((50, 100, 500, 300), lines) == "Table 3: Key ratios"
