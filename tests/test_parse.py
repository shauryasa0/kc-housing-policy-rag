from kcrag.parse import Line, build_blocks, parse_pdf, table_to_markdown


def test_headings_and_levels(sample_pdf, sample_meta):
    doc = parse_pdf(sample_pdf, sample_meta)
    heads = [(b.text, b.level) for b in doc.blocks if b.kind == "heading"]
    assert ("Executive Summary", 1) in heads
    assert ("Key Findings", 2) in heads
    assert ("Methodology", 1) in heads
    assert doc.n_pages == 4


def test_running_headers_and_page_numbers_removed(sample_pdf, sample_meta):
    text = " ".join(b.text for b in parse_pdf(sample_pdf, sample_meta).blocks)
    assert "Synthetic Report 2025" not in text
    assert "Page 2 of 4" not in text


def test_table_extracted_once(sample_pdf, sample_meta):
    blocks = parse_pdf(sample_pdf, sample_meta).blocks
    tables = [b for b in blocks if b.kind == "table"]
    assert len(tables) == 1
    assert "| 2024 | 6,800 | 9,400 |" in tables[0].text
    assert tables[0].page == 2
    # cell text must not leak into paragraph blocks
    assert not any("6,800" in b.text for b in blocks if b.kind != "table")


def test_tables_can_be_disabled(sample_pdf, sample_meta):
    blocks = parse_pdf(sample_pdf, sample_meta, detect_tables=False).blocks
    assert not any(b.kind == "table" for b in blocks)


def test_table_to_markdown_pads_ragged_rows():
    md = table_to_markdown([["a", "b"], ["1"], [None, None]])
    assert md.splitlines() == ["| a | b |", "|---|---|", "| 1 |  |"]


def test_dehyphenation_and_wrapped_heading():
    mk = lambda t, size, y, blk=0: Line(t, size, False, 1, y, y + size, blk, 792)  # noqa: E731
    lines = [
        mk("Shelter Capacity and", 20, 100), mk("Utilization", 20, 121),
        mk("Providers reported in-", 10, 160, 1), mk("creased demand.", 10, 172, 1),
        mk("More body text so ten point is the dominant size here.", 10, 184, 1),
    ]
    blocks = build_blocks(lines, [], n_pages=1)
    assert blocks[0].kind == "heading" and blocks[0].text == "Shelter Capacity and Utilization"
    assert blocks[1].text.startswith("Providers reported increased demand.")
