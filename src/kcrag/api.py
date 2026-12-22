"""FastAPI service: /search (retrieve + rerank + answerability) and /ask (adds a cited answer)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from kcrag.pipeline import Pipeline

INDEX_DIR = Path(os.environ.get("KCRAG_INDEX", "data/index"))
app = FastAPI(title="KC Housing Policy RAG", version="0.3.0")


@lru_cache(maxsize=1)
def pipeline() -> Pipeline:
    if not (INDEX_DIR / "meta.json").exists():
        raise HTTPException(503, f"index not found at {INDEX_DIR}; run `kcrag index` first")
    return Pipeline(INDEX_DIR)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=20)


def _hit_json(h):
    c = h.chunk
    return {"rank": h.rank, "score": round(h.score, 5), "sources": h.sources, "chunk_id": c.chunk_id,
            "title": c.title, "year": c.year, "section": c.section, "pages": [c.page_start, c.page_end],
            "url": c.url, "kind": c.kind, "text": c.text}


@app.get("/health")
def health():
    return {"ok": True, "index": (INDEX_DIR / "meta.json").exists()}


@app.post("/search")
def search(q: Query):
    hits, p = pipeline().retrieve(q.question, q.k)
    return {"p_answerable": p, "hits": [_hit_json(h) for h in hits]}


@app.post("/ask")
def ask(q: Query):
    r = pipeline().ask(q.question, q.k)
    a = r.answer
    return {"answer": a.text if a else None, "abstained": r.abstained, "p_answerable": r.p_answerable,
            "model": a.model if a else None, "usage": a.usage if a else {},
            "citations": [c.__dict__ for c in a.citations] if a else [],
            "hits": [_hit_json(h) for h in r.hits]}
