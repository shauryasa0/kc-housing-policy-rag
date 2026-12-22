"""Score answerability features for train (synthetic) and test (hand-written) questions.

Kept separate from run_all.py on purpose: importing training libraries in the same process
(OpenMP runtimes from LightGBM / datasets alongside PyTorch) slowed cross-encoder inference ~10x
on CPU. Writes experiments/answerability_features.npz, which run_all.py reuses.
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path

import numpy as np

from kcrag.answerability import FEATURES, features, perturb_unanswerable
from kcrag.evaluate import load_questions
from kcrag.rerank import Reranker
from kcrag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]
logging.disable(logging.WARNING)


def main(n_each: int = 600):
    r = Retriever.load(ROOT / "data/index")
    rr = Reranker()
    pairs = [json.loads(x) for x in (ROOT / "data/train/synthetic_queries.jsonl").open()]
    rng = random.Random(0)
    pos = [p["query"] for p in rng.sample(pairs, n_each)]
    neg = perturb_unanswerable([p["query"] for p in rng.sample(pairs, n_each)], seed=1)
    qs = load_questions(ROOT / "eval/questions.jsonl")
    t = time.time()
    rows = []
    for i, q in enumerate(pos + neg + [q["question"] for q in qs]):
        f, _ = features(q, r, rr)
        rows.append([f[n] for n in FEATURES])
        if i % 100 == 0:
            print(f"{i} questions, {time.time() - t:.0f}s", flush=True)
    rows = np.array(rows)
    n = len(pos) + len(neg)
    np.savez(ROOT / "experiments/answerability_features.npz", X=rows[:n],
             y=np.array([1] * len(pos) + [0] * len(neg)), Xte=rows[n:],
             yte=np.array([int(q["answerable"]) for q in qs]))
    print("saved")


if __name__ == "__main__":
    main()
