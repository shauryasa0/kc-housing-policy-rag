"""Retrieval evaluation against eval/questions.jsonl.

A retrieved chunk counts as relevant when it comes from a gold document and its page range
overlaps a gold page range. Page-level gold labels survive re-chunking, so chunking settings
can be compared fairly.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from kcrag.schema import Chunk


def load_questions(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()]


def is_relevant(chunk: Chunk, gold: list[dict]) -> bool:
    return any(chunk.doc_id == g["doc_id"] and chunk.page_start <= g["page_end"]
               and chunk.page_end >= g["page_start"] for g in gold)


def first_relevant_rank(ranked: list[Chunk], gold: list[dict]) -> int | None:
    for r, c in enumerate(ranked, start=1):
        if is_relevant(c, gold):
            return r
    return None


def metrics(first_ranks: list[int | None], ks=(1, 3, 5, 10)) -> dict[str, float]:
    out = {f"recall@{k}": float(np.mean([r is not None and r <= k for r in first_ranks])) for k in ks}
    out["mrr@10"] = float(np.mean([1 / r if r and r <= 10 else 0.0 for r in first_ranks]))
    return {k: round(v, 4) for k, v in out.items()}


def evaluate(search: Callable[[str, int], list[Chunk]], questions: list[dict], depth: int = 10):
    """search(question, k) -> ranked chunks. Uses answerable questions only."""
    qs = [q for q in questions if q["answerable"]]
    ranks = [first_relevant_rank(search(q["question"], depth), q["gold"]) for q in qs]
    per_q = [{"id": q["id"], "rank": r} for q, r in zip(qs, ranks, strict=True)]
    return metrics(ranks), per_q


def bootstrap_ci(first_ranks: list[int | None], k: int = 5, n: int = 2000, seed: int = 0):
    """95% bootstrap CI for recall@k (the eval set is small, so report uncertainty)."""
    hits = np.array([r is not None and r <= k for r in first_ranks], dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(hits, size=(n, len(hits)), replace=True).mean(axis=1)
    return round(float(np.percentile(samples, 2.5)), 4), round(float(np.percentile(samples, 97.5)), 4)
