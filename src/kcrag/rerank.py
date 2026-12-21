"""Cross-encoder reranking of the hybrid candidate list."""

from __future__ import annotations

from kcrag.chunk import contextualize
from kcrag.retrieve import Hit

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=512)

    def scores(self, query: str, hits: list[Hit]) -> list[float]:
        if not hits:
            return []
        return [float(s) for s in self.model.predict([(query, contextualize(h.chunk)) for h in hits],
                                                     batch_size=32, show_progress_bar=False)]

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        scored = sorted(zip(self.scores(query, hits), hits, strict=True), key=lambda t: -t[0])[:k]
        return [Hit(h.chunk, s, r, {**h.sources, "rerank": r}) for r, (s, h) in enumerate(scored, 1)]
