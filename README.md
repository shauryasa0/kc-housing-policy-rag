# kc-housing-policy-rag

A retrieval-augmented question-answering assistant over **public King County and HUD homelessness policy reports**
(KCRHA Point-in-Time counts, the KCRHA Five-Year Plan, HUD reports). Answers cite the exact document and page, and the
system is built to **decline when the sources don't support an answer**.

> Status: **Week 1 of 5, ingestion pipeline.** Retrieval, generation, and evaluation land in later milestones (see roadmap).

## Why this project

Policy reports on homelessness are long, table-heavy PDFs published across several agencies and years. Questions like
*"How did the unsheltered count change between 2022 and 2024?"* require finding the right table in the right report.
The project treats this as an ML retrieval problem with a measurable evaluation, not just an LLM wrapper.

## Architecture

```
sources.yaml ──► download ──► parse ──► chunk ──► [embed + BM25 index] ──► retrieve ──► rerank ──► answerability ──► LLM answer + citations
   (manifest)    (PDFs,       (PyMuPDF:  (section-   (week 2)                (hybrid)    (week 4)   classifier          (week 2)
                 sha256)      headings,  aware,                                                     (week 4)
                              tables,    overlap)
                              de-noise)
```

## Week 1: ingestion pipeline (done)

| Stage | What it does |
|---|---|
| `discover` | Crawls index pages listed in `data/sources.yaml` for new same-site PDF links and writes `data/discovered.yaml` for review. |
| `download` | Fetches every manifest PDF with a polite delay, validates the `%PDF` header, caches files, records SHA-256 checksums. |
| `parse` | PyMuPDF layout parsing: infers body font size per document, detects headings and their levels, removes running headers, footers and page numbers, de-hyphenates wrapped lines, and extracts tables as Markdown (table text is not duplicated in paragraphs). |
| `chunk` | Section-aware chunking: chunks never cross headings, carry the full heading path (e.g. `Findings > Shelter`), page range, and a ~40-word overlap; tiny leftovers merge into the previous chunk; tables become their own chunks with headers repeated when split. |
| `stats` | Chunk count, size distribution, table share, and fraction of chunks without a section (a parse-quality signal). |

**Current corpus:** 18 public KCRHA reports (2016 to 2026 Point-in-Time counts, 2026 subregion and family supplements,
Five-Year Plan and 2025-2030 addendum), about 1,100 pages, producing **1,268 chunks** (328 table chunks, median 156 words,
<1% without a section heading).

Parser tuning from the real corpus: table-of-contents dot-leader lines, stat callouts ("TOTAL: 813"), lowercase wrapped
fragments, all-empty table columns, and number-only chart labels are filtered; "Contents" and "Table of Figures"
sections are skipped.

Each chunk also gets a contextual header (`title (year) / section path`) via `contextualize()` for embedding, which
helps retrieval when a chunk alone doesn't name the report or year.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

kcrag all                 # download -> parse -> chunk -> stats
kcrag discover            # optional: find more PDFs from the index pages
pytest -q                 # tests use a synthetic PDF, no network needed
```

Outputs go to `data/processed/documents.jsonl` and `data/processed/chunks.jsonl` (git-ignored).

## Roadmap

- [x] **Week 1:** source manifest, download, layout-aware parsing, section-aware chunking, tests and CI
- [ ] **Week 2:** BM25 + embedding hybrid retrieval, Claude answer generation with citations, FastAPI + Streamlit, deploy (MVP)
- [ ] **Week 3:** 100-question hand-labeled eval set; fine-tune `bge-small` on LLM-generated query/passage pairs with hard negatives
- [ ] **Week 4:** cross-encoder reranker; answerability classifier (logistic regression vs LightGBM, calibrated) to abstain on unsupported questions; ablation charts
- [ ] **Week 5:** polish, architecture diagram, demo video

## Data

All documents are public reports from their publishers (see `data/sources.yaml` for URLs). PDFs are not redistributed in
this repo; the pipeline downloads them from the original source.
