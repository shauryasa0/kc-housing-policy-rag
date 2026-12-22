"""End-to-end pipeline used by the API and UI: retrieve -> rerank -> abstain? -> answer."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from kcrag.answerability import FEATURES, features
from kcrag.retrieve import Hit, Retriever

CLASSIFIER_PATH = Path(os.environ.get("KCRAG_CLASSIFIER", Path(__file__).parent / "answerability.joblib"))


@dataclass
class Result:
    hits: list[Hit]
    p_answerable: float | None
    abstained: bool
    answer: object | None = None  # kcrag.generate.Answer
    extra: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, index_dir: Path, use_reranker: bool = True, threshold: float = 0.5):
        self.retriever = Retriever.load(index_dir)
        self.reranker = None
        if use_reranker:
            from kcrag.rerank import Reranker

            self.reranker = Reranker()
        self.clf = None
        if CLASSIFIER_PATH.exists():
            import joblib

            self.clf = joblib.load(CLASSIFIER_PATH)
        self.threshold = threshold

    def retrieve(self, question: str, k: int = 5) -> tuple[list[Hit], float | None]:
        f, top = features(question, self.retriever, self.reranker, k=k)
        p = None
        if self.clf is not None:
            p = float(self.clf.predict_proba([[f[n] for n in FEATURES]])[0, 1])
        return top, p

    def ask(self, question: str, k: int = 5, generate: bool = True) -> Result:
        hits, p = self.retrieve(question, k)
        abstain = p is not None and p < self.threshold
        res = Result(hits, p, abstain)
        if generate and not abstain:
            from kcrag.generate import answer

            res.answer = answer(question, hits)
            res.abstained = res.answer.abstained
        return res
