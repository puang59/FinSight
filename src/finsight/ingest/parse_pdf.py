"""Page-level PDF parsing: reading-order text, headings/section paths, header/footer removal."""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from finsight.config import ParseConfig, TablesConfig
from finsight.ingest.tables import (
    TableRecord,
    extract_tables_pdfplumber,
    extract_tables_pymupdf,
    find_caption,
    is_valid_table,
    normalize_grid,
    overlap_fraction,
    to_markdown,
)
from finsight.utils.text import clean_text, is_page_number, line_signature, normalize_unicode

log = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]


@dataclass
class Line:
    """One visual text line with its dominant font properties."""

    text: str
    size: float
    bold: bool
    bbox: BBox


@dataclass
class Block:
    """A PyMuPDF text block (paragraph-ish) made of lines."""

    lines: list[Line]
    bbox: BBox

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)


@dataclass
class PageRecord:
    """Parsed page (1-indexed page number)."""

    doc_id: str
    page: int
    text: str
    headings: list[str]
    section_path: str
    has_tables: bool
    char_count: int
    is_scanned: bool = False
    blocks: list[dict[str, str]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """Serializable record."""
        return self.__dict__.copy()


# ---------------------------------------------------------------------- extraction
def page_blocks(page: pymupdf.Page) -> list[Block]:
    """Text blocks with per-line font size/bold info from page.get_text('dict')."""
    out: list[Block] = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        lines: list[Line] = []
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans or abs(ln["dir"][1]) > 0.1:  # skip rotated text (watermarks, side tabs)
                continue
            text = normalize_unicode("".join(s["text"] for s in ln["spans"])).strip()
            chars = sum(len(s["text"]) for s in spans)
            size = sum(s["size"] * len(s["text"]) for s in spans) / max(1, chars)
            bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
            lines.append(Line(text, round(size, 1), bool(bold), tuple(ln["bbox"])))  # type: ignore[arg-type]
        if lines:
            out.append(Block(lines, tuple(b["bbox"])))  # type: ignore[arg-type]
    return out


def reading_order(blocks: list[Block], page_width: float) -> list[Block]:
    """Order blocks top-to-bottom; within bands between full-width blocks, left column first."""
    full_w = page_width * 0.6
    ordered: list[Block] = []
    pending: list[Block] = []

    def flush() -> None:
        mid = page_width / 2
        left = sorted([b for b in pending if b.bbox[0] < mid], key=lambda b: (b.bbox[1], b.bbox[0]))
        right = sorted(
            [b for b in pending if b.bbox[0] >= mid], key=lambda b: (b.bbox[1], b.bbox[0])
        )
        ordered.extend(left + right)
        pending.clear()

    for b in sorted(blocks, key=lambda b: (round(b.bbox[1]), b.bbox[0])):
        if b.bbox[2] - b.bbox[0] >= full_w:
            flush()
            ordered.append(b)
        else:
            pending.append(b)
    flush()
    return ordered


# --------------------------------------------------------------- header / footer
def find_repeated_lines(
    pages: list[tuple[float, list[Block]]], cfg: ParseConfig
) -> set[tuple[str, str]]:
    """(zone, signature) pairs of lines repeating in the header/footer band on >ratio of pages."""
    if len(pages) < 4:
        return set()
    repeated: set[tuple[str, str]] = set()
    # odd and even pages are counted separately: running heads often alternate (mirrored layouts)
    for parity in (0, 1):
        subset = pages[parity::2]
        counts: Counter[tuple[str, str]] = Counter()
        for height, blocks in subset:
            seen: set[tuple[str, str]] = set()
            for b in blocks:
                for ln in b.lines:
                    seen.add((_position_key(ln.bbox, height, cfg), line_signature(ln.text)))
            counts.update(seen)
        n = len(subset)
        repeated |= {k for k, c in counts.items() if c / n > cfg.header_footer_min_ratio}
    return repeated


def _position_key(bbox: BBox, height: float, cfg: ParseConfig) -> str:
    """Header/footer zone name, or a coarse grid position for lines elsewhere on the page."""
    return _zone(bbox, height, cfg) or f"y{round(bbox[1] / 12)}"


def _zone(bbox: BBox, height: float, cfg: ParseConfig) -> str | None:
    band = height * cfg.header_footer_band
    if bbox[3] <= band:
        return "top"
    if bbox[1] >= height - band:
        return "bottom"
    return None


# ------------------------------------------------------------------------ headings
def despace(text: str) -> str:
    """Collapse letter-spaced lines ('R E P O R T' -> 'REPORT'); double spaces stay word gaps."""
    tokens = text.split()
    if len(tokens) < 4 or sum(len(t) <= 2 for t in tokens) / len(tokens) < 0.7:
        return text
    words = re.split(r"\s{2,}", text.strip())
    return " ".join(w.replace(" ", "") for w in words)


def is_heading(line: Line, body_size: float, cfg: ParseConfig) -> bool:
    """Heuristic: bigger-than-body bold text, or a short ALL-CAPS line."""
    text = line.text.strip()
    if not text or len(text) > cfg.heading_max_chars or is_page_number(text):
        return False
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3 or len(letters) < 0.7 * len(text.replace(" ", "")):
        return False  # numbers / chart labels ('FY25 FY24', 'US $ 10.83 billion')
    if not any(sum(ch.isalpha() for ch in w) >= 4 for w in text.split()):
        return False
    big = line.size >= body_size * cfg.heading_size_ratio
    if big and (line.bold or line.size >= body_size * 1.35):
        return True
    words = text.split()
    is_caps = sum(c.isupper() for c in letters) / len(letters) > 0.9
    return is_caps and len(words) <= cfg.caps_heading_max_words and not text.endswith(".")


class SectionTracker:
    """Maintains a running heading stack -> 'A > B > C' section path."""

    def __init__(self, max_depth: int) -> None:
        self.stack: list[tuple[float, str]] = []
        self.max_depth = max_depth

    def push(self, size: float, text: str) -> None:
        """Register a heading; pops headings of the same or smaller size."""
        while self.stack and self.stack[-1][0] <= size + 0.3:
            self.stack.pop()
        self.stack.append((size, text[:80]))
        self.stack = self.stack[-self.max_depth :]

    @property
    def path(self) -> str:
        return " > ".join(t for _, t in self.stack)


# ---------------------------------------------------------------------- main entry
def parse_document(
    pdf_path: str | Path,
    doc_id: str,
    parse_cfg: ParseConfig,
    tables_cfg: TablesConfig,
) -> tuple[list[PageRecord], list[TableRecord]]:
    """Parse a PDF into page records and table records."""
    pdf_path = str(pdf_path)
    doc = pymupdf.open(pdf_path)
    raw_pages: list[tuple[float, list[Block]]] = []
    for page in doc:
        raw_pages.append((page.rect.height, page_blocks(page)))

    repeated = find_repeated_lines(raw_pages, parse_cfg)
    sizes = [ln.size for _, bl in raw_pages for b in bl for ln in b.lines for _ in ln.text]
    body_size = statistics.median(sizes) if sizes else 10.0

    tracker = SectionTracker(parse_cfg.max_section_depth)
    pages: list[PageRecord] = []
    tables: list[TableRecord] = []
    for idx, page in enumerate(doc):
        page_no = idx + 1
        height, blocks = raw_pages[idx]
        # --- tables first, so their regions can be removed from the plain text
        raw_tables = (
            extract_tables_pymupdf(page)
            if tables_cfg.engine == "pymupdf"
            else extract_tables_pdfplumber(pdf_path, idx)
        )
        page_tables: list[TableRecord] = []
        all_lines = [(ln.bbox, ln.text) for b in blocks for ln in b.lines]
        for bbox, grid in raw_tables:
            header, rows = normalize_grid(grid)
            if not is_valid_table(header, rows, tables_cfg):
                continue
            page_tables.append(
                TableRecord(
                    doc_id=doc_id,
                    page=page_no,
                    table_index=len(page_tables),
                    bbox=bbox,
                    header=header,
                    rows=rows,
                    caption=find_caption(bbox, all_lines),
                    markdown=to_markdown(header, rows),
                    n_rows=len(rows) + 1,
                    n_cols=len(header),
                )
            )
        blocks = [
            b
            for b in blocks
            if not any(
                overlap_fraction(b.bbox, t.bbox) > tables_cfg.bbox_overlap_remove
                for t in page_tables
            )
        ]

        # --- text in reading order, minus headers/footers/page numbers; track headings
        out_blocks: list[dict[str, str]] = []
        headings: list[str] = []
        seen_blocks: set[str] = set()
        start_path = tracker.path
        for b in reading_order(blocks, page.rect.width):
            kept: list[Line] = []
            for ln in b.lines:
                zone = _zone(ln.bbox, height, parse_cfg)
                key = (_position_key(ln.bbox, height, parse_cfg), line_signature(ln.text))
                if key in repeated:
                    continue
                if zone and is_page_number(ln.text):
                    continue
                kept.append(ln)
            if not kept:
                continue
            for ln in kept:
                ln.text = despace(ln.text)
            sig = " ".join(ln.text for ln in kept)
            if sig in seen_blocks:  # duplicated text layers (fake-bold overprint)
                continue
            seen_blocks.add(sig)
            if all(is_heading(ln, body_size, parse_cfg) for ln in kept):
                head = clean_text(" ".join(ln.text for ln in kept))
                if head:
                    tracker.push(max(ln.size for ln in kept), head)
                    headings.append(head)
                    out_blocks.append({"kind": "heading", "text": head, "section": tracker.path})
                continue
            text = clean_text("\n".join(ln.text for ln in kept))
            if text:
                out_blocks.append({"kind": "para", "text": text, "section": tracker.path})

        # tables get the section path active where they sit (nearest heading above)
        for t in page_tables:
            above = [ob for ob in out_blocks if ob["kind"] == "heading"]
            t.section_path = tracker.path if above else start_path
        tables.extend(page_tables)

        text = "\n\n".join(ob["text"] for ob in out_blocks)
        scanned = len(text) < parse_cfg.scanned_min_chars and bool(page.get_images())
        if scanned:
            log.warning(
                "%s p.%d looks scanned (no text layer); OCR is out of scope", doc_id, page_no
            )
        pages.append(
            PageRecord(
                doc_id=doc_id,
                page=page_no,
                text=text,
                headings=headings,
                section_path=start_path or tracker.path,
                has_tables=bool(page_tables),
                char_count=len(text),
                is_scanned=scanned,
                blocks=out_blocks,
            )
        )
    doc.close()
    return pages, tables
