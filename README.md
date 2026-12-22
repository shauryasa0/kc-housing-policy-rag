# kc-housing-policy-rag

A retrieval-augmented question-answering assistant over **public King County homelessness reports**
(KCRHA Point-in-Time counts 2016 to 2026, the 2026 subregion and family supplements, and the KCRHA
Five-Year Plan and its 2025-2030 addendum). Answers cite the exact report and page, and a trained
**answerability classifier** decides when the system should decline instead of guessing.

**Live demo:** https://kc-housing-policy-rag.streamlit.app (search-only: hybrid retrieval, reranking and the answerability classifier run live; Claude-written answers turn on when an API key is configured).

Independent personal project, inspired by my research work with KCRHA and UW. It uses only
public documents and is not affiliated with or endorsed by KCRHA.

![Retrieval ablation](experiments/retrieval_ablation.png)

## Results

All numbers come from `python experiments/run_all.py` and are stored in
[`experiments/results.json`](experiments/results.json).

**Evaluation set:** 88 answerable questions labeled with the report and page(s) that answer them,
plus 25 on-topic questions the corpus cannot answer (other cities, missing years, data the reports
don't contain). See [`eval/questions.jsonl`](eval/questions.jsonl). A retrieved chunk counts as a hit
if it comes from a gold report and overlaps a gold page, so labels survive re-chunking.

### Retrieval (88 answerable questions)

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25 | 0.52 | 0.73 | **0.82** | 0.86 | 0.64 |
| Dense (bge-small) | 0.33 | 0.55 | **0.74** | 0.84 | 0.48 |
| Hybrid (RRF) | 0.50 | 0.77 | **0.85** | 0.93 | 0.65 |
| Dense (fine-tuned run 1) | 0.31 | 0.53 | **0.69** | 0.83 | 0.47 |
| Hybrid (fine-tuned run 1) | 0.42 | 0.78 | **0.82** | 0.95 | 0.60 |
| **Hybrid + cross-encoder rerank** | 0.67 | 0.89 | **0.94** | 0.99 | 0.78 |

Takeaways:

- **Hybrid beats either retriever alone.** BM25 is strong here because policy questions often hinge
  on exact numbers and named programs; dense retrieval adds paraphrase matches. RRF fusion lifts
  recall@10 from 0.86 (BM25) to 0.93.
- **The cross-encoder reranker is the biggest single gain:** recall@5 0.85 to 0.94 and MRR@10
  0.65 to 0.78 over hybrid retrieval.
- **Fine-tuning run 1 did not help (a negative result, kept on purpose).** Training bge-small on
  2,592 doc2query questions with mined hard negatives lowered dense recall@5 from 0.74 to 0.69.
  Re-encoding at 512 tokens did not recover it, which points to the training data rather than
  truncation: doc2query (trained on MS MARCO web queries) writes short, generic questions ("what is
  the pit count?") that look little like real policy questions. Next experiments are listed below.
- The eval set is small, so 95% bootstrap intervals are wide (shown in the chart). Questions were
  written while reading specific passages, which can favor lexical overlap and BM25.

### Answerability (abstention)

Test set: the 113 hand-written questions (88 answerable, 25 not). Decision threshold 0.5, fixed in advance.

| Model | AUC | Brier | Unanswerable correctly declined | Answerable wrongly declined | Precision of "decline" |
|---|---|---|---|---|---|
| Logistic regression | 0.57 | 0.33 | 12/25 | 42/88 | 0.22 |
| **LightGBM (isotonic-calibrated, deployed)** | **0.81** | **0.13** | **10/25** | **1/88** | **0.91** |

The deployed classifier is conservative: when it declines it is right 91% of the time, and it
wrongly blocked only 1 of 88 answerable questions, but it still lets 15 of 25 out-of-scope
questions through. Those reach the generator, whose prompt also requires it to decline when the
passages don't contain the answer, so the two layers work together. Logistic regression barely
beats chance on the hand-written set: its strongest feature (proper nouns missing from the
passages) fits the synthetic "other city" negatives but not questions like "What is the median rent
in Seattle?", where every name does appear in the corpus. The tree model uses interactions between
reranker confidence and retriever agreement that transfer better. Better synthetic negatives are
the obvious next step.

![Calibration](experiments/answerability_calibration.png)

The classifier uses only retrieval signals (dense and BM25 score shape, reranker confidence,
retriever agreement, query-term coverage, year and proper-noun matches), not the question topic,
so it can generalize to new questions. It is trained on synthetic data (doc2query questions as
in-scope, the same questions moved to another city or an uncovered year as out-of-scope) and tested
on the hand-written set, which it never sees during training.

## Architecture

```
sources.yaml -> download -> parse -> chunk -> BM25 + bge-small index
                                                   |
question -> hybrid retrieval (RRF) -> cross-encoder rerank -> answerability classifier
                                                                  |            |
                                                              abstain     Claude answer with
                                                                          citations (report + page)
```

| Stage | Module | Notes |
|---|---|---|
| Ingest | `sources.py`, `parse.py` | PyMuPDF layout parsing: heading levels from font size, running header/footer removal, tables to Markdown, TOC and chart-label filtering |
| Chunk | `chunk.py` | Section-aware, ~300 words, 40-word overlap, section path and page range on every chunk |
| Retrieve | `retrieve.py` | BM25 (number-aware tokenizer) + `BAAI/bge-small-en-v1.5`, Reciprocal Rank Fusion |
| Rerank | `rerank.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 30 |
| Abstain | `answerability.py` | Logistic regression vs calibrated LightGBM on 16 retrieval features |
| Answer | `generate.py` | Claude Messages API with the Citations feature; each passage is a document block, so every citation maps to a report and page |
| Serve | `api.py`, `app.py` | FastAPI (`/search`, `/ask`) and a Streamlit UI; deployed on Streamlit Community Cloud (`requirements.txt`, prebuilt index in `data/index/`); `Dockerfile` for self-hosting |
| Fine-tune | `synth.py`, `finetune.py` | doc2query-T5 synthetic questions (eval pages excluded), hard-negative mining, MultipleNegativesRankingLoss |

**Corpus:** 18 reports, about 1,100 pages, 1,268 chunks (328 tables).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app,train]"

kcrag all                      # download -> parse -> chunk -> stats
kcrag index                    # BM25 + embedding index
kcrag search "How many people live in vehicles?"
ant auth login                 # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
kcrag ask "How many people live in vehicles in King County?"
streamlit run app.py           # web UI
uvicorn kcrag.api:app          # REST API

python experiments/run_all.py  # reproduce every number above (CPU: about 1.5 hours)
pytest -q
```

The answer model defaults to `claude-opus-5-6` (set `KCRAG_MODEL` to change it). Note that Claude
Opus 5.6 requires 30-day data retention on the API account.

## Experiment log and next steps

| Run | Change | Dense R@5 | Notes |
|---|---|---|---|
| base | `bge-small-en-v1.5` | 0.74 | |
| ft-1 | 1 epoch, lr 2e-5, batch 16, 256 tokens, doc2query queries | 0.69 | negative; query style mismatch |

Planned: lower learning rate / fewer steps; filter synthetic questions by round-trip consistency
(keep a question only if its source passage ranks top-3); LLM-written questions in the style of the
eval set; train the reranker instead of the bi-encoder.

## Data

All documents are public reports (URLs in `data/sources.yaml`). PDFs are downloaded from the
original publisher and not redistributed here.
