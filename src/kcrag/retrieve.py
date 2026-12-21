"""Hybrid retrieval: BM25 (lexical) + dense embeddings, fused with Reciprocal Rank Fusion.

Indexes are built once from data/processed/chunks.jsonl and saved to data/index/.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kcrag.chunk import contextualize
from kcrag.schema import Chunk

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models expect this instruction on queries (not on passages)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was were what "
    "when where which who why will with did does do".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps numbers like 16,385 or 3.4 intact, drops stopwords."""
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int
    sources: dict[str, int]  # retriever name -> rank in that retriever (1-based)


def rrf(rankings: dict[str, list[int]], k: int = 60) -> list[tuple[int, float, dict[str, int]]]:
    """Reciprocal Rank Fusion. rankings: name -> list of doc indices, best first."""
    scores: dict[int, float] = {}
    where: dict[int, dict[str, int]] = {}
    for name, ranked in rankings.items():
        for r, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + r)
            where.setdefault(idx, {})[name] = r
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return [(i, scores[i], where[i]) for i in order]


class BM25Index:
    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts])

    def search(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [int(i) for i in top if scores[i] > 0]


class DenseIndex:
    def __init__(self, model_name: str = DEFAULT_MODEL, embeddings: np.ndarray | None = None,
                 query_prefix: str = QUERY_PREFIX):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self._model = None
        self.emb = embeddings

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def build(self, texts: list[str], batch_size: int = 32) -> DenseIndex:
        self.emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                     show_progress_bar=True).astype(np.float32)
        return self

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self.model.encode([self.query_prefix + q for q in queries],
                                 normalize_embeddings=True).astype(np.float32)

    def search(self, query: str, k: int) -> list[int]:
        return self.search_vec(self.encode_queries([query])[0], k)

    def search_vec(self, qv: np.ndarray, k: int) -> list[int]:
        sims = self.emb @ qv
        return [int(i) for i in np.argsort(-sims)[:k]]


class Retriever:
    """mode: 'bm25' | 'dense' | 'hybrid'."""

    def __init__(self, chunks: list[Chunk], bm25: BM25Index, dense: DenseIndex | None):
        self.chunks, self.bm25, self.dense = chunks, bm25, dense

    @classmethod
    def build(cls, chunks: list[Chunk], model_name: str | None = DEFAULT_MODEL) -> Retriever:
        texts = [contextualize(c) for c in chunks]
        dense = DenseIndex(model_name).build(texts) if model_name else None
        return cls(chunks, BM25Index(texts), dense)

    def rankings(self, query: str, depth: int = 50, mode: str = "hybrid") -> dict[str, list[int]]:
        out = {}
        if mode in ("bm25", "hybrid"):
            out["bm25"] = self.bm25.search(query, depth)
        if mode in ("dense", "hybrid"):
            if self.dense is None:
                raise ValueError("dense index not built")
            out["dense"] = self.dense.search(query, depth)
        return out

    def search(self, query: str, k: int = 5, mode: str = "hybrid", depth: int = 50) -> list[Hit]:
        fused = rrf(self.rankings(query, depth, mode))[:k]
        return [Hit(self.chunks[i], s, r, src) for r, (i, s, src) in enumerate(fused, start=1)]

    # persistence -------------------------------------------------------------------------------
    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        with (d / "chunks.jsonl").open("w") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")
        with (d / "bm25.pkl").open("wb") as f:
            pickle.dump(self.bm25, f)
        if self.dense is not None:
            np.save(d / "dense.npy", self.dense.emb)
        (d / "meta.json").write_text(json.dumps(
            {"model": self.dense.model_name if self.dense else None, "n_chunks": len(self.chunks)}))

    @classmethod
    def load(cls, d: Path, model_override: str | None = None) -> Retriever:
        chunks = [Chunk.model_validate_json(x) for x in (d / "chunks.jsonl").open()]
        with (d / "bm25.pkl").open("rb") as f:
            bm25 = pickle.load(f)  # noqa: S301 - local file we wrote
        meta = json.loads((d / "meta.json").read_text())
        dense = None
        if meta["model"]:
            dense = DenseIndex(model_override or meta["model"], np.load(d / "dense.npy"))
        return cls(chunks, bm25, dense)
