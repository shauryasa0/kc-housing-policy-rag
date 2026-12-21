"""FastAPI service: /search (retrieval only) and /ask (retrieve + answer with citations)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from kcrag.retrieve import Retriever

INDEX_DIR = Path(os.environ.get("KCRAG_INDEX", "data/index"))
app = FastAPI(title="KC Housing Policy RAG", version="0.2.0")


@lru_cache(maxsize=1)
def retriever() -> Retriever:
    if not (INDEX_DIR / "meta.json").exists():
        raise HTTPException(503, f"index not found at {INDEX_DIR}; run `kcrag index` first")
    return Retriever.load(INDEX_DIR)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid", pattern="^(bm25|dense|hybrid)$")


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
    return {"hits": [_hit_json(h) for h in retriever().search(q.question, k=q.k, mode=q.mode)]}


@app.post("/ask")
def ask(q: Query):
    from kcrag.generate import answer

    hits = retriever().search(q.question, k=q.k, mode=q.mode)
    a = answer(q.question, hits)
    return {"answer": a.text, "abstained": a.abstained, "model": a.model, "usage": a.usage,
            "citations": [c.__dict__ for c in a.citations], "hits": [_hit_json(h) for h in hits]}
