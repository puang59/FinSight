"""Table extraction (PyMuPDF find_tables, pdfplumber fallback) and Markdown conversion."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pymupdf

from finsight.config import TablesConfig
from finsight.utils.text import normalize_unicode

log = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]
_CAPTION = re.compile(r"^(table|schedule|note|exhibit|annex(ure)?|chart)\s*[\w.\-()]*", re.I)
_WS = re.compile(r"\s+")


@dataclass
class TableRecord:
    """A table found on a page."""

    doc_id: str
    page: int
    table_index: int
    bbox: BBox
    header: list[str]
    rows: list[list[str]]
    caption: str = ""
    section_path: str = ""
    markdown: str = ""
    n_rows: int = 0
    n_cols: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """Serializable record (the brief's tables.jsonl schema + header/rows/bbox)."""
        return {
            "doc_id": self.doc_id,
            "page": self.page,
            "table_index": self.table_index,
            "caption": self.caption,
            "section_path": self.section_path,
            "markdown": self.markdown,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "header": self.header,
            "rows": self.rows,
            "bbox": list(self.bbox),
        }


def clean_cell(cell: Any) -> str:
    """Normalize one cell; numbers keep their original formatting, e.g. '(1,234)'."""
    if cell is None:
        return ""
    text = normalize_unicode(str(cell))
    text = _WS.sub(" ", text.replace("-\n", "")).strip()
    return text.replace("|", "\\|")


def normalize_grid(raw: list[list[Any]]) -> tuple[list[str], list[list[str]]]:
    """Clean a raw cell grid: forward-fill merged header cells, drop empty rows/columns."""
    if not raw:
        return [], []
    width = max(len(r) for r in raw)
    grid = [list(r) + [None] * (width - len(r)) for r in raw]
    header_raw = grid[0]
    header: list[str] = []
    prev = ""
    for cell in header_raw:
        if cell is None and prev:
            header.append(prev)  # merged cell spanning columns
        else:
            prev = clean_cell(cell)
            header.append(prev)
    body = [[clean_cell(c) for c in r] for r in grid[1:]]
    body = [r for r in body if any(r)]
    keep = [j for j in range(width) if header[j] or any(r[j] for r in body)]
    header = [header[j] for j in keep]
    body = [[r[j] for j in keep] for r in body]
    return header, body


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    """Render header + rows as a GitHub-style Markdown table."""
    if not header:
        return ""
    head = "| " + " | ".join(h or " " for h in header) + " |"
    sep = "| " + " | ".join("---" for _ in header) + " |"
    body = ["| " + " | ".join(c or " " for c in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def split_rows(header: list[str], rows: list[list[str]], max_rows: int) -> list[str]:
    """Split a large table into Markdown parts of ≤max_rows rows, repeating the header."""
    if len(rows) <= max_rows:
        return [to_markdown(header, rows)]
    return [to_markdown(header, rows[i : i + max_rows]) for i in range(0, len(rows), max_rows)]


def filled_ratio(header: list[str], rows: list[list[str]]) -> float:
    """Fraction of non-empty cells."""
    cells = [*header, *[c for r in rows for c in r]]
    return sum(1 for c in cells if c) / max(1, len(cells))


def is_valid_table(header: list[str], rows: list[list[str]], cfg: TablesConfig) -> bool:
    """Keep tables with ≥min_rows rows, ≥min_cols columns and enough filled cells."""
    return (
        len(rows) + 1 >= cfg.min_rows
        and len(rows) >= 1
        and len(header) >= cfg.min_cols
        and filled_ratio(header, rows) >= cfg.min_filled_ratio
    )


def extract_tables_pymupdf(page: pymupdf.Page) -> list[tuple[BBox, list[list[Any]]]]:
    """Raw (bbox, grid) tuples using PyMuPDF's table finder."""
    try:
        found = page.find_tables()
    except Exception as e:  # noqa: BLE001
        log.warning("find_tables failed on page %d: %s", page.number + 1, e)
        return []
    return [(tuple(t.bbox), t.extract()) for t in found.tables]  # type: ignore[misc]


def extract_tables_pdfplumber(pdf_path: str, page_index: int) -> list[tuple[BBox, list[list[Any]]]]:
    """Raw (bbox, grid) tuples using pdfplumber (slower fallback engine)."""
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        return [(tuple(t.bbox), t.extract()) for t in page.find_tables()]  # type: ignore[misc]


def overlap_fraction(inner: BBox, outer: BBox) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return (x1 - x0) * (y1 - y0) / area


def find_caption(table_bbox: BBox, lines: list[tuple[BBox, str]], max_gap: float = 40.0) -> str:
    """Closest short line just above the table; prefer 'Table 3: ...' style captions."""
    above = [
        (table_bbox[1] - b[3], t)
        for b, t in lines
        if b[3] <= table_bbox[1] + 2 and table_bbox[1] - b[3] <= max_gap and t.strip()
    ]
    above.sort()
    for _, t in above:
        if _CAPTION.match(t.strip()):
            return t.strip()
    for _, t in above:
        if len(t) <= 120:
            return t.strip()
    return ""
