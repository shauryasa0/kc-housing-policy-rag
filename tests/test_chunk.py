from kcrag.chunk import ChunkConfig, chunk_doc, contextualize, split_sentences, split_table
from kcrag.parse import parse_pdf
from kcrag.schema import Block, ParsedDoc


def _doc(blocks):
    return ParsedDoc(doc_id="d", title="T", url="u", publisher="p", year=2024, n_pages=3,
                     blocks=blocks)


def test_chunks_respect_sections_and_size(sample_pdf, sample_meta):
    cfg = ChunkConfig(target_words=120, max_words=180, overlap_words=20, min_words=15)
    chunks = chunk_doc(parse_pdf(sample_pdf, sample_meta), cfg)
    assert chunks, "expected chunks"
    assert all(c.n_words <= cfg.max_words + cfg.overlap_words for c in chunks)
    sections = {c.section for c in chunks}
    assert "Executive Summary > Key Findings" in sections
    assert "Methodology > Limitations" in sections
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_table_chunk_keeps_section_and_page(sample_pdf, sample_meta):
    chunks = chunk_doc(parse_pdf(sample_pdf, sample_meta))
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert tables[0].section == "Executive Summary > Shelter Capacity"
    assert tables[0].page_start == tables[0].page_end == 2


def test_overlap_between_consecutive_chunks():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_doc(_doc([Block(kind="heading", text="S", page=1, level=1),
                             Block(kind="text", text=text, page=1)]),
                       ChunkConfig(target_words=100, overlap_words=10))
    assert len(chunks) > 2
    first_tail = chunks[0].text.split()[-10:]
    assert chunks[1].text.split()[:10] == first_tail


def test_tiny_leftover_merged_into_previous():
    big = "word " * 290
    chunks = chunk_doc(_doc([Block(kind="text", text=big, page=1),
                             Block(kind="text", text="tiny tail here.", page=2)]))
    assert len(chunks) == 1
    assert chunks[0].page_start == 1 and chunks[0].page_end == 2


def test_heading_stack_pops_to_level():
    blocks = [Block(kind="heading", text="A", page=1, level=1),
              Block(kind="heading", text="A1", page=1, level=2),
              Block(kind="text", text="x " * 50, page=1),
              Block(kind="heading", text="B", page=2, level=1),
              Block(kind="text", text="y " * 50, page=2)]
    assert [c.section for c in chunk_doc(_doc(blocks))] == ["A > A1", "B"]


def test_split_sentences_hard_splits_run_on():
    pieces = split_sentences("w " * 250, max_words=100)
    assert [len(p.split()) for p in pieces] == [100, 100, 50]


def test_split_table_repeats_header():
    md = "| h |\n|---|\n" + "\n".join(f"| {i} |" for i in range(30))
    parts = split_table(md, max_rows=25)
    assert len(parts) == 2 and all(p.startswith("| h |\n|---|") for p in parts)


def test_contextualize_includes_title_and_section():
    c = chunk_doc(_doc([Block(kind="heading", text="Findings", page=1, level=1),
                        Block(kind="text", text="z " * 60, page=1)]))[0]
    assert contextualize(c).startswith("T (2024)\nSection: Findings")


def test_navigation_sections_skipped_and_hidden_from_path():
    blocks = [Block(kind="heading", text="Report", page=1, level=1),
              Block(kind="heading", text="Table of Contents", page=1, level=2),
              Block(kind="text", text="Intro 3 Findings 7 Methods 12 " * 5, page=1),
              Block(kind="heading", text="Findings", page=2, level=3),
              Block(kind="text", text="real words " * 30, page=2)]
    chunks = chunk_doc(_doc(blocks))
    assert [c.section for c in chunks] == ["Report > Findings"]


def test_numeric_fragments_dropped():
    blocks = [Block(kind="heading", text="S", page=1, level=1),
              Block(kind="text", text="13,368 7,685 57% 5,683 43%", page=1),
              Block(kind="text", text="27% of the unsheltered population live in vehicles.", page=1)]
    assert "13,368" not in chunk_doc(_doc(blocks))[0].text
