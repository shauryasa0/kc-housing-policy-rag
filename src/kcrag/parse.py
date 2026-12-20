"""PDF -> structured blocks (headings, paragraphs, tables) with page numbers.

Heuristics, all computed per document:
* body font size = character-weighted mode of span sizes
* heading = short line noticeably larger than body text, or a short all-bold line
* running headers/footers = lines repeated in the top/bottom margin of many pages
* tables = PyMuPDF table detection, rendered as Markdown; their text is not duplicated
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from kcrag.schema import Block, ParsedDoc, SourceDoc

HEADING_SIZE_RATIO = 1.18
MAX_HEADING_WORDS = 16
MARGIN_FRAC = 0.08
REPEAT_FRAC = 0.5
_BOLD_FLAG = 1 << 4
_PAGE_NUM = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.IGNORECASE)
_TOC_LINE = re.compile(r"(\.\s?){4,}\s*\d*\s*$")  # "Executive Summary ........ 4"


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    page: int
    y0: float
    y1: float
    block_no: int
    page_height: float


def _norm(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _inside(bbox, rects) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in rects)


def table_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]  # drop all-empty columns
    rows = [[r[j] for j in keep] for r in rows]
    width = len(keep)
    header, *body = rows
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def _extract(doc: pymupdf.Document, detect_tables: bool):
    lines: list[Line] = []
    tables: list[tuple[int, float, str]] = []  # (page, y0, markdown)
    for pno, page in enumerate(doc, start=1):
        rects = []
        if detect_tables:
            try:
                found = page.find_tables()
            except Exception:  # table detection is best-effort
                found = None
            for t in found.tables if found else []:
                md = table_to_markdown(t.extract())
                if md and md.count("\n") >= 2:  # header + separator + >=1 row
                    rects.append(pymupdf.Rect(t.bbox))
                    tables.append((pno, t.bbox[1], md))
        height = page.rect.height
        for b_no, block in enumerate(page.get_text("dict")["blocks"]):
            if block.get("type") != 0:
                continue
            for ln in block["lines"]:
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(s["text"].strip() for s in spans)
                if rects and _inside(ln["bbox"], rects):
                    continue
                n = sum(len(s["text"]) for s in spans)
                size = sum(s["size"] * len(s["text"]) for s in spans) / n
                bold = all(s["flags"] & _BOLD_FLAG or "bold" in s["font"].lower() for s in spans)
                lines.append(Line(text, round(size, 1), bold, pno, ln["bbox"][1], ln["bbox"][3],
                                  b_no, height))
    return lines, tables


def _body_size(lines: list[Line]) -> float:
    weights: Counter[float] = Counter()
    for ln in lines:
        weights[ln.size] += len(ln.text)
    return weights.most_common(1)[0][0] if weights else 10.0


def _running_lines(lines: list[Line], n_pages: int) -> set[str]:
    if n_pages < 3:
        return set()
    pages_with: dict[str, set[int]] = {}
    for ln in lines:
        in_margin = ln.y1 < ln.page_height * MARGIN_FRAC or ln.y0 > ln.page_height * (1 - MARGIN_FRAC)
        if in_margin:
            pages_with.setdefault(_norm(ln.text), set()).add(ln.page)
    return {t for t, pages in pages_with.items() if len(pages) >= max(2, REPEAT_FRAC * n_pages)}


def _is_heading(ln: Line, body: float) -> bool:
    words = ln.text.split()
    if not words or len(words) > MAX_HEADING_WORDS or not any(c.isalpha() for c in ln.text):
        return False
    if sum(any(c.isalpha() for c in w) for w in words) / len(words) <= 0.5:
        return False  # stat callouts like "TOTAL: 813" or "26% Increase"
    if not (ln.text[0].isupper() or ln.text[0].isdigit()):
        return False  # wrapped sentence fragments ("system", "of the plan") are not headings
    if ln.size >= body * HEADING_SIZE_RATIO:
        return True
    return ln.bold and ln.size >= body * 0.95 and len(words) <= 10 and not ln.text.endswith((".", ","))


def _join(parts: list[str]) -> str:
    text = ""
    for p in parts:
        if text.endswith("-") and p[:1].islower():
            text = text[:-1] + p  # de-hyphenate a wrapped word
        else:
            text = f"{text} {p}" if text else p
    return re.sub(r"\s+", " ", text).strip()


def build_blocks(lines: list[Line], tables, n_pages: int) -> list[Block]:
    body = _body_size(lines)
    running = _running_lines(lines, n_pages)
    kept = [ln for ln in lines if _norm(ln.text) not in running
            and not _PAGE_NUM.match(ln.text) and not _TOC_LINE.search(ln.text)]

    heading_sizes = sorted({ln.size for ln in kept if _is_heading(ln, body)}, reverse=True)
    level_of = {s: min(i + 1, 3) for i, s in enumerate(heading_sizes)}

    # (page, y, order, block) so tables land in reading position
    items: list[tuple[int, float, int, Block]] = []
    buf: list[Line] = []

    def flush():
        if buf:
            text = _join([b.text for b in buf])
            items.append((buf[0].page, buf[0].y0, len(items), Block(kind="text", text=text,
                                                                    page=buf[0].page)))
            buf.clear()

    prev_heading: Line | None = None
    for ln in kept:
        if _is_heading(ln, body):
            flush()
            # merge a heading that wraps onto a second line
            if (prev_heading and items and items[-1][3].kind == "heading"
                    and prev_heading.page == ln.page and prev_heading.size == ln.size
                    and ln.y0 - prev_heading.y1 < ln.size):
                page, y, order, blk = items[-1]
                items[-1] = (page, y, order, blk.model_copy(update={"text": f"{blk.text} {ln.text}"}))
            else:
                lvl = level_of.get(ln.size, 3) if ln.size >= body * HEADING_SIZE_RATIO else 3
                items.append((ln.page, ln.y0, len(items),
                              Block(kind="heading", text=ln.text, page=ln.page, level=lvl)))
            prev_heading = ln
            continue
        prev_heading = None
        if buf and (ln.page != buf[-1].page or ln.block_no != buf[-1].block_no):
            flush()
        buf.append(ln)
    flush()

    for pno, y0, md in tables:
        items.append((pno, y0, len(items), Block(kind="table", text=md, page=pno)))
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    return [b for *_, b in items]


def parse_pdf(path: Path, meta: SourceDoc, detect_tables: bool = True) -> ParsedDoc:
    with pymupdf.open(path) as doc:
        lines, tables = _extract(doc, detect_tables)
        n_pages = doc.page_count
    return ParsedDoc(doc_id=meta.id, title=meta.title, url=meta.url, publisher=meta.publisher,
                     year=meta.year, n_pages=n_pages, blocks=build_blocks(lines, tables, n_pages))
