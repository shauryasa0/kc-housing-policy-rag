"""Synthetic training queries with doc2query (T5), no API key needed.

For each chunk we sample a few plausible search queries. Chunks on pages that appear in the
evaluation set are excluded so the fine-tuned model never trains on eval passages.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from kcrag.evaluate import is_relevant, load_questions
from kcrag.schema import Chunk

DOC2QUERY = "doc2query/msmarco-t5-base-v1"


def eval_safe_chunks(chunks: list[Chunk], questions_path: Path) -> list[Chunk]:
    gold = [g for q in load_questions(questions_path) for g in q["gold"]]
    return [c for c in chunks if not is_relevant(c, gold)]


def _clean(q: str) -> str | None:
    q = re.sub(r"\s+", " ", q).strip()
    if len(q.split()) < 3 or not re.search(r"[a-zA-Z]{3}", q):
        return None
    return q if q.endswith("?") else q + "?"


def generate_queries(chunks: list[Chunk], n_per_chunk: int = 3, batch_size: int = 16,
                     model_name: str = DOC2QUERY, seed: int = 0) -> list[dict]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).eval()
    pairs: list[dict] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        enc = tok([c.text for c in batch], max_length=384, truncation=True, padding=True,
                  return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**enc, max_length=48, do_sample=True, top_p=0.95, top_k=10,
                                 num_return_sequences=n_per_chunk)
        texts = tok.batch_decode(out, skip_special_tokens=True)
        for j, c in enumerate(batch):
            seen = set()
            for q in texts[j * n_per_chunk:(j + 1) * n_per_chunk]:
                q = _clean(q)
                if q and q.lower() not in seen:
                    seen.add(q.lower())
                    pairs.append({"query": q, "chunk_id": c.chunk_id})
        print(f"  {min(i + batch_size, len(chunks))}/{len(chunks)} chunks", flush=True)
    return pairs


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
