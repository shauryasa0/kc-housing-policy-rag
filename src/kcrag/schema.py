"""Data models shared across the pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SourceDoc(BaseModel):
    """One entry from data/sources.yaml."""

    id: str
    title: str
    url: str
    publisher: str = "unknown"
    year: int | None = None


class Block(BaseModel):
    """A contiguous piece of a page: a heading, a paragraph, or a table."""

    kind: str  # "heading" | "text" | "table"
    text: str
    page: int  # 1-based
    level: int = 0  # heading level (1 = largest); 0 for non-headings


class ParsedDoc(BaseModel):
    doc_id: str
    title: str
    url: str
    publisher: str
    year: int | None
    n_pages: int
    blocks: list[Block]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    url: str
    year: int | None
    section: str = Field(description="Heading path, e.g. 'Findings > Shelter'")
    page_start: int
    page_end: int
    kind: str  # "text" | "table"
    text: str
    n_words: int
