"""Section-aware chunking.

Rules:
* chunks never cross a section boundary (a heading starts a new section)
* paragraphs are packed up to `target_words`; oversized paragraphs are split on sentences
* consecutive chunks in a section share `overlap_words` of trailing context
* tiny leftovers (< `min_words`) are merged into the previous chunk of the same section
* tables become their own chunks; large tables are split by rows, repeating the header
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kcrag.schema import Block, Chunk, ParsedDoc

_NAV = re.compile(r"^(table of contents|contents|list of (figures|tables)|table of figures)$", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class ChunkConfig:
    target_words: int = 300
    max_words: int = 420
    overlap_words: int = 40
    min_words: int = 40
    table_max_rows: int = 25


def _words(text: str) -> int:
    return len(text.split())


def split_sentences(text: str, max_words: int) -> list[str]:
    """Split text into pieces of at most max_words, breaking on sentence ends when possible."""
    if _words(text) <= max_words:
        return [text]
    pieces, cur = [], []
    for sent in _SENT.split(text):
        sw = sent.split()
        if len(sw) > max_words:  # a single run-on "sentence": hard split on words
            if cur:
                pieces.append(" ".join(cur))
                cur = []
            pieces += [" ".join(sw[i:i + max_words]) for i in range(0, len(sw), max_words)]
            continue
        if len(cur) + len(sw) > max_words and cur:
            pieces.append(" ".join(cur))
            cur = []
        cur += sw
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _tail(text: str, n: int) -> str:
    return " ".join(text.split()[-n:]) if n > 0 else ""


def split_table(md: str, max_rows: int) -> list[str]:
    lines = md.splitlines()
    header, sep, rows = lines[0], lines[1], lines[2:]
    if len(rows) <= max_rows:
        return [md]
    return ["\n".join([header, sep, *rows[i:i + max_rows]]) for i in range(0, len(rows), max_rows)]


class _Section:
    def __init__(self, path: str):
        self.path = path
        self.paras: list[tuple[str, int]] = []  # (text, page)


def _sections(blocks: list[Block]):
    """Yield (section_path, block) pairs, tracking a heading stack."""
    stack: list[tuple[int, str]] = []
    for b in blocks:
        if b.kind == "heading":
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text))
            yield _path(stack), False, b
        else:
            in_nav = bool(stack) and bool(_NAV.match(_strip_label(stack[-1][1])))
            yield _path(stack) or "(front matter)", in_nav, b


def _strip_label(heading: str) -> str:
    """'Appendix 4: Table of Figures' -> 'Table of Figures'."""
    return re.sub(r"^(appendix\s+\w+|[A-Z0-9.]+)\s*[:.\-]\s*", "", heading.strip(), flags=re.I)


def _path(stack: list[tuple[int, str]]) -> str:
    """Heading path, leaving out navigation headings such as 'Contents'."""
    return " > ".join(t for _, t in stack if not _NAV.match(_strip_label(t)))


def is_noise(text: str, max_words: int = 15) -> bool:
    """Short fragments that are mostly numbers (chart labels, axis ticks)."""
    words = text.split()
    if len(words) >= max_words:
        return False
    alpha = sum(any(c.isalpha() for c in w) for w in words)
    return alpha / max(len(words), 1) < 0.4


def chunk_doc(doc: ParsedDoc, cfg: ChunkConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkConfig()
    raw: list[dict] = []

    def emit(path: str, kind: str, text: str, p0: int, p1: int):
        raw.append(dict(section=path, kind=kind, text=text.strip(), page_start=p0, page_end=p1))

    def pack(sec: _Section):
        units: list[tuple[str, int]] = []
        for text, page in sec.paras:
            units += [(piece, page) for piece in split_sentences(text, cfg.target_words)]
        cur: list[str] = []
        pages: list[int] = []
        carry = ""
        for text, page in units:
            if cur and _words(" ".join(cur)) + _words(text) > cfg.target_words:
                body = " ".join(cur)
                emit(sec.path, "text", f"{carry} {body}" if carry else body, pages[0], pages[-1])
                carry = _tail(body, cfg.overlap_words)
                cur, pages = [], []
            cur.append(text)
            pages.append(page)
        if cur:
            body = " ".join(cur)
            prev = raw[-1] if raw else None
            if (_words(body) < cfg.min_words and prev and prev["section"] == sec.path
                    and prev["kind"] == "text"
                    and _words(prev["text"]) + _words(body) <= cfg.max_words):
                prev["text"] += " " + body
                prev["page_end"] = max(prev["page_end"], pages[-1])
            else:
                emit(sec.path, "text", f"{carry} {body}" if carry else body, pages[0], pages[-1])

    sec: _Section | None = None
    for path, in_nav, b in _sections(doc.blocks):
        if in_nav or (b.kind == "text" and is_noise(b.text)):
            continue
        if sec is None or path != sec.path:
            if sec:
                pack(sec)
            sec = _Section(path)
        if b.kind == "text":
            sec.paras.append((b.text, b.page))
        elif b.kind == "table":
            for part in split_table(b.text, cfg.table_max_rows):
                emit(path, "table", part, b.page, b.page)
    if sec:
        pack(sec)

    return [
        Chunk(chunk_id=f"{doc.doc_id}:{i:04d}", doc_id=doc.doc_id, title=doc.title, url=doc.url,
              year=doc.year, n_words=_words(r["text"]), **r)
        for i, r in enumerate(raw) if r["text"]
    ]


def contextualize(chunk: Chunk) -> str:
    """Text to embed/index: document title and section path prepended to the chunk body."""
    return f"{chunk.title} ({chunk.year or 'n.d.'})\nSection: {chunk.section}\n\n{chunk.text}"
