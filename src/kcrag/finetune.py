"""Fine-tune the bi-encoder on synthetic (query, passage) pairs with mined hard negatives.

Loss: MultipleNegativesRankingLoss (in-batch negatives + one mined hard negative per pair).
Hard negatives are the base model's top-ranked passages for the query that are NOT the source
passage and do not come from the same page of the same report (avoids false negatives).
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from kcrag.chunk import contextualize
from kcrag.retrieve import QUERY_PREFIX, DenseIndex
from kcrag.schema import Chunk


@dataclass
class FinetuneConfig:
    base_model: str = "BAAI/bge-small-en-v1.5"
    epochs: int = 1
    batch_size: int = 16
    max_seq_length: int = 256  # keeps CPU training within ~4 GB RAM
    lr: float = 2e-5
    warmup_ratio: float = 0.1
    hard_negative_rank_range: tuple[int, int] = (3, 30)  # skip the very top: often true positives
    seed: int = 42
    output_dir: str = "models/bge-small-kc"


def mine_hard_negatives(pairs: list[dict], chunks: list[Chunk], dense: DenseIndex,
                        rank_range=(3, 30), seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
    qv = dense.encode_queries([p["query"] for p in pairs])
    sims = qv @ dense.emb.T
    out = []
    for p, row in zip(pairs, sims, strict=True):
        pos = chunks[by_id[p["chunk_id"]]]
        cands = [int(i) for i in np.argsort(-row)[rank_range[0]:rank_range[1]]
                 if not (chunks[i].doc_id == pos.doc_id
                         and chunks[i].page_start <= pos.page_end and chunks[i].page_end >= pos.page_start)]
        if cands:
            out.append({**p, "negative_id": chunks[rng.choice(cands[:10])].chunk_id})
    return out


def train(triplets: list[dict], chunks: list[Chunk], cfg: FinetuneConfig) -> Path:
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    text = {c.chunk_id: contextualize(c) for c in chunks}
    ds = Dataset.from_dict({
        "anchor": [QUERY_PREFIX + t["query"] for t in triplets],
        "positive": [text[t["chunk_id"]] for t in triplets],
        "negative": [text[t["negative_id"]] for t in triplets],
    }).shuffle(seed=cfg.seed)
    model = SentenceTransformer(cfg.base_model, device="cpu")
    model.max_seq_length = cfg.max_seq_length
    args = SentenceTransformerTrainingArguments(
        output_dir=cfg.output_dir, num_train_epochs=cfg.epochs, per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.lr, warmup_ratio=cfg.warmup_ratio, seed=cfg.seed,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # duplicate passages in a batch = false negatives
        logging_steps=10, save_strategy="no", report_to="none",
    )
    SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                               loss=MultipleNegativesRankingLoss(model)).train()
    out = Path(cfg.output_dir)
    model.save(str(out))
    (out / "kcrag_finetune_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    return out
