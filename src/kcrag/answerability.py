"""Answerability classifier: decide whether retrieved passages can answer the question.

The model sees only retrieval signals (no question text classifier), so it generalizes across
topics. Positive label = the question is answerable AND a relevant passage is in the top k.
Train on synthetic queries; test on the hand-written eval set (fully held out).
"""

from __future__ import annotations

import random
import re

import numpy as np

from kcrag.retrieve import Retriever, tokenize

FEATURES = [
    "dense_top1", "dense_gap12", "dense_mean5", "bm25_top1", "bm25_top1_ratio",
    "rerank_top1", "rerank_gap12", "rerank_mean3", "retriever_overlap10", "top1_in_both",
    "query_cov_top1", "query_cov_top3", "query_len", "query_has_year", "year_in_top3",
    "proper_nouns_missing",
]
_PROPER = re.compile(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]{2,}\b")


def proper_nouns_missing(question: str, texts: list[str]) -> float:
    """Share of capitalized words in the question (not sentence-initial) absent from the passages."""
    names = {m.group(0).lower() for m in _PROPER.finditer(question.strip())}
    if not names:
        return 0.0
    blob = " ".join(texts).lower()
    return sum(n not in blob for n in names) / len(names)
_YEAR = re.compile(r"\b(19|20)\d{2}\b")


def features(question: str, r: Retriever, reranker, k: int = 5, depth: int = 20) -> tuple[dict, list]:
    qv = r.dense.encode_queries([question])[0]
    dsims = r.dense.emb @ qv
    dense_rank = [int(i) for i in np.argsort(-dsims)[:depth]]
    bm_scores = r.bm25.bm25.get_scores(tokenize(question))
    bm_rank = [int(i) for i in np.argsort(-bm_scores)[:depth]]
    from kcrag.retrieve import Hit, rrf

    fused = rrf({"bm25": bm_rank, "dense": dense_rank})[:depth]
    cands = [Hit(r.chunks[i], s, n, src) for n, (i, s, src) in enumerate(fused, 1)]
    if reranker:
        raw = reranker.scores(question, cands)
        order = sorted(range(len(cands)), key=lambda i: -raw[i])
        rs = [raw[i] for i in order]
        top = [Hit(cands[i].chunk, raw[i], n, {**cands[i].sources, "rerank": n})
               for n, i in enumerate(order[:k], 1)]
    else:
        rs, top = [0.0] * 3, cands[:k]
    qt = set(tokenize(question))
    cov = [len(qt & set(tokenize(h.chunk.text))) / max(len(qt), 1) for h in top[:3]]
    q_years_any = bool(_YEAR.search(question))
    q_years = {m.group(0) for m in _YEAR.finditer(question)}
    top_years = {m.group(0) for h in top[:3] for m in _YEAR.finditer(f"{h.chunk.title} {h.chunk.text}")}
    ds = np.sort(dsims)[::-1]
    f = {
        "dense_top1": float(ds[0]), "dense_gap12": float(ds[0] - ds[1]), "dense_mean5": float(ds[:5].mean()),
        "bm25_top1": float(bm_scores[bm_rank[0]]),
        "bm25_top1_ratio": float(bm_scores[bm_rank[0]] / (np.mean(bm_scores[bm_rank[:10]]) + 1e-6)),
        "rerank_top1": rs[0], "rerank_gap12": rs[0] - rs[1] if len(rs) > 1 else 0.0,
        "rerank_mean3": float(np.mean(rs[:3])),
        "retriever_overlap10": len(set(bm_rank[:10]) & set(dense_rank[:10])) / 10,
        "top1_in_both": float(top[0].chunk.chunk_id in {r.chunks[i].chunk_id for i in bm_rank[:10]}
                              and top[0].chunk.chunk_id in {r.chunks[i].chunk_id for i in dense_rank[:10]}),
        "query_cov_top1": cov[0], "query_cov_top3": max(cov), "query_len": len(question.split()),
        "query_has_year": float(q_years_any),
        "year_in_top3": float(bool(q_years) and bool(q_years & top_years)) if q_years else 1.0,
        "proper_nouns_missing": proper_nouns_missing(
            question, [f"{h.chunk.title} {h.chunk.section} {h.chunk.text}" for h in top[:3]]),
    }
    return f, top


OTHER_PLACES = ["Portland", "Denver", "Phoenix", "Boston", "Atlanta", "Chicago", "Spokane", "Tacoma",
                "San Diego", "Houston", "Miami", "Austin", "Sacramento", "Oakland", "Minneapolis"]
_PLACE = re.compile(r"\b(King County|Seattle|Vashon(-Maury)?( Island)?|KCRHA|Washington)\b")


def perturb_unanswerable(queries: list[str], seed: int = 0) -> list[str]:
    """Make out-of-corpus questions by moving them to another city or to an uncovered year."""
    rng = random.Random(seed)
    out = []
    for q in queries:
        if _PLACE.search(q):
            out.append(_PLACE.sub(rng.choice(OTHER_PLACES), q, count=1))
        elif _YEAR.search(q):
            out.append(_YEAR.sub(str(rng.choice([2005, 2009, 2011, 2013, 2029, 2031])), q, count=1))
        else:
            out.append(f"In {rng.choice(OTHER_PLACES)}, {q[0].lower()}{q[1:]}")
    return out
