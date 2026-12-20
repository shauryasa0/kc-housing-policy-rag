"""Builds a small synthetic report PDF so tests need no network access."""

from __future__ import annotations

import pymupdf
import pytest

from kcrag.schema import SourceDoc

LOREM = (
    "The regional system served more households this year than last year. "
    "Shelter capacity grew in several sub-regions, while unsheltered counts fell. "
    "Providers reported longer stays in emergency shelter for families with children. "
)




TABLE = [["Year", "Sheltered", "Unsheltered"], ["2023", "6,100", "8,900"],
         ["2024", "6,800", "9,400"], ["2025", "7,200", "9,100"]]


def _draw_table(page, top, left=72, col_w=150, row_h=24):
    n_rows, n_cols = len(TABLE), len(TABLE[0])
    for r in range(n_rows + 1):
        y = top + r * row_h
        page.draw_line((left, y), (left + n_cols * col_w, y))
    for c in range(n_cols + 1):
        x = left + c * col_w
        page.draw_line((x, top), (x, top + n_rows * row_h))
    for r, row in enumerate(TABLE):
        for c, cell in enumerate(row):
            page.insert_text((left + c * col_w + 6, top + r * row_h + 16), cell, fontsize=10)


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "sample.pdf"
    doc = pymupdf.open()
    css = "body{font-size:10pt} h1{font-size:20pt} h2{font-size:14pt}"
    pages = [
        f"<h1>Executive Summary</h1><p>{LOREM * 3}</p><h2>Key Findings</h2><p>{LOREM * 6}</p>",
        f"<h2>Shelter Capacity</h2><p>{LOREM * 4}</p>"
        "<div style='height:120pt'></div>"
        f"<p>{LOREM * 2}</p>",
        f"<h1>Methodology</h1><p>{LOREM * 10}</p>",
        f"<h2>Limitations</h2><p>Counts are a single-night estimate. {LOREM}</p>",
    ]
    for i, html in enumerate(pages, start=1):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 30), "King County Synthetic Report 2025", fontsize=8)
        page.insert_text((290, 770), f"Page {i} of {len(pages)}", fontsize=8)
        if i == 2:
            page.insert_htmlbox(pymupdf.Rect(72, 60, 540, 300), html.split("<div")[0], css=css)
            _draw_table(page, top=330)
            page.insert_htmlbox(pymupdf.Rect(72, 480, 540, 740), f"<p>{LOREM * 2}</p>", css=css)
        else:
            page.insert_htmlbox(pymupdf.Rect(72, 60, 540, 740), html, css=css)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def sample_meta():
    return SourceDoc(id="synthetic-2025", title="Synthetic Report", url="https://example.org/r.pdf",
                     publisher="test", year=2025)
