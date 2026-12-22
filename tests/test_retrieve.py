from types import SimpleNamespace

import numpy as np

from kcrag.generate import ABSTAIN, _assemble, answer
from kcrag.retrieve import BM25Index, DenseIndex, Retriever, rrf, tokenize
from kcrag.schema import Chunk


def _chunk(i, text, title="Report"):
    return Chunk(chunk_id=f"d:{i}", doc_id="d", title=title, url="https://e.org/r.pdf", year=2024,
                 section="S", page_start=i + 1, page_end=i + 1, kind="text", text=text,
                 n_words=len(text.split()))


CHUNKS = [_chunk(0, "Unsheltered count rose to 9,810 people living outside."),
          _chunk(1, "Vehicle residency: 27% of unsheltered people live in vehicles."),
          _chunk(2, "The Five-Year Plan sets goals for shelter capacity and housing.")]


def test_tokenize_keeps_numbers_drops_stopwords():
    assert tokenize("What is the count of 16,385 people in 2024?") == ["count", "16385", "people", "2024"]


def test_rrf_prefers_items_ranked_by_both():
    fused = rrf({"a": [1, 2, 3], "b": [2, 3, 1]})
    assert fused[0][0] == 2
    assert fused[0][2] == {"a": 2, "b": 1}


def test_bm25_search_ranks_lexical_match_first():
    idx = BM25Index([c.text for c in CHUNKS])
    assert idx.search("vehicles", 3)[0] == 1
    assert idx.search("zzz", 3) == []


class FakeDense(DenseIndex):
    """Bag-of-words vectors so tests need no model download."""

    vocab = sorted({w for c in CHUNKS for w in tokenize(c.text)})

    @classmethod
    def _vec(cls, text):
        v = np.array([tokenize(text).count(w) for w in cls.vocab], dtype=np.float32)
        return v / (np.linalg.norm(v) or 1)

    def encode_queries(self, queries):
        return np.stack([self._vec(q) for q in queries])


def test_hybrid_retriever_and_persistence(tmp_path):
    dense = FakeDense("fake", np.stack([FakeDense._vec(c.text) for c in CHUNKS]))
    r = Retriever(CHUNKS, BM25Index([c.text for c in CHUNKS]), dense)
    hits = r.search("shelter capacity plan goals", k=2)
    assert hits[0].chunk.chunk_id == "d:2" and set(hits[0].sources) == {"bm25", "dense"}
    r.save(tmp_path)
    loaded = Retriever.load(tmp_path)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in CHUNKS]
    assert loaded.bm25.search("vehicles", 1) == [1]
    assert np.allclose(loaded.dense.emb, dense.emb)


def _resp(blocks, stop="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop, model="m",
                           usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_assemble_numbers_citations_and_dedupes():
    cit = lambda i, t: SimpleNamespace(document_index=i, cited_text=t)  # noqa: E731
    hits = [SimpleNamespace(chunk=c) for c in CHUNKS]
    resp = _resp([SimpleNamespace(type="text", text="About 27% live in vehicles",
                                  citations=[cit(1, "27% of unsheltered people")]),
                  SimpleNamespace(type="text", text=", and 9,810 were unsheltered.",
                                  citations=[cit(0, "9,810 people"), cit(1, "27% of unsheltered people")])])
    a = _assemble(resp, hits)
    assert a.text == "About 27% live in vehicles [1], and 9,810 were unsheltered. [2] [1]"
    assert [(c.n, c.chunk_id, c.page_start) for c in a.citations] == [(1, "d:1", 2), (2, "d:0", 1)]
    assert not a.abstained


def test_answer_abstains_without_hits_or_on_refusal():
    assert answer("q", []).abstained

    class Client:
        beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: _resp([], stop="refusal")))

    a = answer("q", [SimpleNamespace(chunk=CHUNKS[0])], client=Client())
    assert a.abstained and a.text == ABSTAIN


def test_answerability_helpers():
    from kcrag.answerability import perturb_unanswerable, proper_nouns_missing

    assert proper_nouns_missing("What was Portland's count in Seattle?", ["seattle data"]) == 0.5
    assert proper_nouns_missing("how many people?", ["x"]) == 0.0
    out = perturb_unanswerable(["How many in King County?", "What changed in 2024?", "What is RDS?"])
    assert "King County" not in out[0] and "2024" not in out[1] and out[2].startswith("In ")
