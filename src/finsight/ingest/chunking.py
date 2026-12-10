"""Chunking strategies (fixed / recursive / structure) behind one interface."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from finsight.config import AppConfig, DocumentSpec, StrategyConfig
from finsight.ingest.tables import split_rows
from finsight.utils.text import count_tokens, decode, encode, split_sentences, unwrap_lines

log = logging.getLogger(__name__)


class Chunk(BaseModel):
    """A retrievable unit of text with page-level provenance."""

    chunk_id: str
    doc_id: str
    title: str
    company: str
    doc_type: str
    fiscal_year: int | None
    page_start: int
    page_end: int
    section_path: str
    chunk_type: Literal["text", "table"]
    text: str
    display_text: str
    n_tokens: int
    # [char_offset_in_display_text, page] for each page start inside a multi-page chunk,
    # so citations can name the page a snippet really comes from (not just page_start)
    page_offsets: list[list[int]] = []


@dataclass
class Piece:
    """Intermediate unit before merging into chunks."""

    text: str
    page: int
    section: str
    tokens: int


def contextual_header(doc: DocumentSpec, section: str, page: int) -> str:
    """'[title | section | p.N]' prefix prepended to the embedded text (not the display text)."""
    return f"[{doc.title} | {section or '-'} | p.{page}]\n"


class _Builder:
    """Assigns deterministic chunk IDs and builds Chunk objects."""

    def __init__(self, doc: DocumentSpec, params: StrategyConfig, encoding: str) -> None:
        self.doc = doc
        self.params = params
        self.encoding = encoding
        self.counters: dict[int, int] = defaultdict(int)
        self.chunks: list[Chunk] = []

    def header(self, section: str, page: int) -> str:
        return contextual_header(self.doc, section, page) if self.params.contextual_header else ""

    def budget(self, section: str, page: int) -> int:
        """Tokens available for content once the header is counted."""
        return self.params.max_tokens - count_tokens(self.header(section, page), self.encoding)

    def add(
        self,
        display: str,
        page_start: int,
        page_end: int,
        section: str,
        kind: str = "text",
        page_offsets: list[list[int]] | None = None,
    ) -> None:
        offsets = page_offsets if page_offsets and page_end > page_start else []
        display = display.strip()
        if not display:
            return
        text = self.header(section, page_start) + display
        n = count_tokens(text, self.encoding)
        if n > self.params.max_tokens:  # safety net: hard-trim content to the budget
            ids = encode(display, self.encoding)[: self.budget(section, page_start)]
            display = decode(ids, self.encoding).strip()
            text = self.header(section, page_start) + display
            n = count_tokens(text, self.encoding)
        idx = self.counters[page_start]
        self.counters[page_start] += 1
        self.chunks.append(
            Chunk(
                chunk_id=f"{self.doc.doc_id}:p{page_start}:{idx}",
                doc_id=self.doc.doc_id,
                title=self.doc.title,
                company=self.doc.company,
                doc_type=self.doc.doc_type,
                fiscal_year=self.doc.fiscal_year,
                page_start=page_start,
                page_end=page_end,
                section_path=section,
                chunk_type=kind,  # type: ignore[arg-type]
                text=text,
                display_text=display,
                n_tokens=n,
                page_offsets=offsets,
            )
        )


def token_windows(text: str, size: int, overlap: int, encoding: str) -> list[str]:
    """Split text into windows of `size` tokens with `overlap` tokens of overlap."""
    ids = encode(text, encoding)
    if not ids:
        return []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(ids), step):
        out.append(decode(ids[start : start + size], encoding))
        if start + size >= len(ids):
            break
    return out


def _tables_by_page(tables: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for t in tables:
        by_page[t["page"]].append(t)
    return by_page


def _table_text(t: dict[str, Any]) -> str:
    cap = f"{t['caption']}\n" if t.get("caption") else ""
    return f"{cap}{t['markdown']}"


# --------------------------------------------------------------------------- fixed
def chunk_fixed(
    doc: DocumentSpec,
    pages: list[dict[str, Any]],
    tables: list[dict[str, Any]],
    params: StrategyConfig,
    encoding: str,
) -> list[Chunk]:
    """Fixed token windows over each page's text (tables appended inline); never crosses pages."""
    b = _Builder(doc, params, encoding)
    by_page = _tables_by_page(tables)
    for p in pages:
        body = "\n\n".join([p["text"], *[_table_text(t) for t in by_page.get(p["page"], [])]])
        section = p.get("section_path", "")
        budget = b.budget(section, p["page"])
        overlap = min(params.overlap, budget // 2)
        for win in token_windows(body, budget, overlap, encoding):
            b.add(win, p["page"], p["page"], section)
    return b.chunks


# ----------------------------------------------------------------------- recursive
def _split_to_pieces(text: str, page: int, section: str, budget: int, enc: str) -> list[Piece]:
    """Paragraph -> sentences -> token windows until each piece fits the budget."""
    n = count_tokens(text, enc)
    if n <= budget:
        return [Piece(text, page, section, n)]
    out: list[Piece] = []
    for sent in split_sentences(text):
        sn = count_tokens(sent, enc)
        if sn <= budget:
            out.append(Piece(sent, page, section, sn))
        else:
            for win in token_windows(sent, budget, 0, enc):
                out.append(Piece(win, page, section, count_tokens(win, enc)))
    return out


def _merge(pieces: list[Piece], b: _Builder, enc: str, kind: str = "text") -> None:
    """Greedily merge neighbours within one section, spanning at most 2 consecutive pages."""
    cur: list[Piece] = []

    def flush() -> None:
        if cur:
            offsets: list[list[int]] = []
            pos = 0
            for i, p in enumerate(cur):
                if i == 0 or p.page != cur[i - 1].page:
                    offsets.append([pos, p.page])
                pos += len(p.text) + 2
            b.add(
                "\n\n".join(p.text for p in cur),
                cur[0].page,
                cur[-1].page,
                cur[0].section,
                kind,
                offsets,
            )
            cur.clear()

    for piece in pieces:
        if cur:
            same_section = piece.section == cur[0].section
            pages_ok = piece.page - cur[0].page <= 1
            budget = b.budget(cur[0].section, cur[0].page)
            joined = "\n\n".join([*(p.text for p in cur), piece.text])
            fits = count_tokens(joined, enc) <= budget
            if not (same_section and pages_ok and fits):
                flush()
        cur.append(piece)
    flush()


def _merge_small(chunks: list[Chunk], min_tokens: int, b: _Builder) -> list[Chunk]:
    """Fold chunks below min_tokens into the previous chunk of the same section if it fits."""
    if min_tokens <= 0:
        return chunks
    out: list[Chunk] = []
    for c in chunks:
        prev = out[-1] if out else None
        if (
            prev is not None
            and c.chunk_type == prev.chunk_type == "text"
            and c.n_tokens < min_tokens
            and c.section_path == prev.section_path
            and c.page_end - prev.page_start <= 1
        ):
            display = prev.display_text + "\n\n" + c.display_text
            text = b.header(prev.section_path, prev.page_start) + display
            n = count_tokens(text, b.encoding)
            if n <= b.params.max_tokens:
                shift = len(prev.display_text) + 2
                offsets = (prev.page_offsets or [[0, prev.page_start]]) + [
                    [o + shift, pg] for o, pg in (c.page_offsets or [[0, c.page_start]])
                ]
                dedup: list[list[int]] = []
                for o, pg in offsets:
                    if not dedup or dedup[-1][1] != pg:
                        dedup.append([o, pg])
                out[-1] = prev.model_copy(
                    update={
                        "display_text": display,
                        "text": text,
                        "n_tokens": n,
                        "page_end": c.page_end,
                        "page_offsets": dedup if c.page_end > prev.page_start else [],
                    }
                )
                continue
        out.append(c)
    return out


def _page_pieces(
    pages: list[dict[str, Any]], b: _Builder, enc: str, inline_tables: dict[int, list[dict]]
) -> list[Piece]:
    pieces: list[Piece] = []
    for p in pages:
        blocks = p.get("blocks") or [
            {"kind": "para", "text": p["text"], "section": p.get("section_path", "")}
        ]
        pending_heading = ""
        for blk in blocks:
            section = blk.get("section", "")
            if blk["kind"] == "heading":
                pending_heading = (pending_heading + "\n" + blk["text"]).strip()
                continue
            text = unwrap_lines(blk["text"])
            if pending_heading:
                text = f"{pending_heading}\n{text}"
                pending_heading = ""
            pieces.extend(
                _split_to_pieces(text, p["page"], section, b.budget(section, p["page"]), enc)
            )
        for t in inline_tables.get(p["page"], []):
            section = t.get("section_path", "")
            budget = b.budget(section, p["page"])
            pieces.extend(_split_to_pieces(_table_text(t), p["page"], section, budget, enc))
    return pieces


def chunk_recursive(
    doc: DocumentSpec,
    pages: list[dict[str, Any]],
    tables: list[dict[str, Any]],
    params: StrategyConfig,
    encoding: str,
    tables_inline: bool = True,
) -> list[Chunk]:
    """Headings -> paragraphs -> sentences, merged within a section (≤2 pages)."""
    b = _Builder(doc, params, encoding)
    inline = _tables_by_page(tables) if tables_inline else {}
    _merge(_page_pieces(pages, b, encoding, inline), b, encoding)
    b.chunks = _merge_small(b.chunks, params.min_tokens, b)
    return b.chunks


# ----------------------------------------------------------------------- structure
def chunk_tables(
    doc: DocumentSpec,
    tables: list[dict[str, Any]],
    params: StrategyConfig,
    encoding: str,
    max_rows: int,
    builder: _Builder | None = None,
) -> list[Chunk]:
    """Every table is its own chunk; big tables are split by row groups repeating the header."""
    b = builder or _Builder(doc, params, encoding)
    for t in tables:
        section = t.get("section_path", "")
        cap = f"{t['caption']}\n" if t.get("caption") else ""
        sec = f"Section: {section}\n" if section else ""
        budget = b.budget(section, t["page"]) - count_tokens(cap + sec, encoding)
        header, rows = t.get("header") or [], t.get("rows") or []
        rows_per = max_rows
        parts = split_rows(header, rows, rows_per) if header else [t["markdown"]]
        while header and rows_per > 1 and any(count_tokens(p, encoding) > budget for p in parts):
            rows_per = max(1, rows_per // 2)
            parts = split_rows(header, rows, rows_per)
        for part in parts:
            b.add(cap + sec + part, t["page"], t["page"], section, kind="table")
    return b.chunks


def chunk_structure(
    doc: DocumentSpec,
    pages: list[dict[str, Any]],
    tables: list[dict[str, Any]],
    params: StrategyConfig,
    encoding: str,
    max_rows: int = 25,
) -> list[Chunk]:
    """`recursive` for text + every table as its own chunk."""
    b = _Builder(doc, params, encoding)
    _merge(_page_pieces(pages, b, encoding, {}), b, encoding)
    b.chunks = _merge_small(b.chunks, params.min_tokens, b)
    chunk_tables(doc, tables, params, encoding, max_rows, builder=b)
    b.chunks.sort(key=lambda c: (c.page_start, c.chunk_type == "table"))
    return b.chunks


def chunk(
    doc: DocumentSpec,
    pages: list[dict[str, Any]],
    tables: list[dict[str, Any]],
    params: StrategyConfig,
    encoding: str = "cl100k_base",
    max_rows: int = 25,
) -> list[Chunk]:
    """Single entry point: dispatch on params.method."""
    if params.method == "fixed":
        return chunk_fixed(doc, pages, tables, params, encoding)
    if params.method == "recursive":
        return chunk_recursive(doc, pages, tables, params, encoding)
    return chunk_structure(doc, pages, tables, params, encoding, max_rows)


def chunk_corpus(cfg: AppConfig, strategy: str) -> list[Chunk]:
    """Chunk every parsed document in the manifest with a named strategy."""
    from finsight.ingest.pipeline import load_parsed

    params = cfg.ingest.chunking.strategies[strategy]
    out: list[Chunk] = []
    for doc in cfg.corpus.documents:
        pages, tables = load_parsed(cfg, doc.doc_id)
        out.extend(
            chunk(
                doc,
                pages,
                tables,
                params,
                cfg.ingest.tokenizer,
                cfg.ingest.tables.max_rows_per_chunk,
            )
        )
    return out
