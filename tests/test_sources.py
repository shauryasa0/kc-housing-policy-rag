from pathlib import Path

import pytest

from kcrag.schema import SourceDoc
from kcrag.sources import discover, download_all, extract_pdf_links, load_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_real_manifest_loads():
    docs, index_pages = load_manifest(ROOT / "data" / "sources.yaml")
    assert len(docs) >= 10
    assert all(d.url.startswith("https://") and d.url.endswith(".pdf") for d in docs)
    assert index_pages


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("documents:\n  - {id: a, title: A, url: x}\n  - {id: a, title: B, url: y}\n")
    with pytest.raises(ValueError):
        load_manifest(p)


def test_extract_pdf_links_same_host_only():
    html = """<a href="/r/a.pdf">a</a> <a href='https://kcrha.org/b.PDF?x=1'>b</a>
              <a href="https://other.org/c.pdf">c</a> <a href="/r/a.pdf">dup</a>"""
    assert extract_pdf_links(html, "https://kcrha.org/data/") == [
        "https://kcrha.org/r/a.pdf", "https://kcrha.org/b.PDF"]


class FakeResp:
    def __init__(self, content=b"", text=""):
        self.content, self.text = content, text

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url, timeout):
        self.calls.append(url)
        return self.pages[url]


def test_discover_skips_known_and_guesses_year():
    known = [SourceDoc(id="a", title="A", url="https://h.org/a.pdf")]
    s = FakeSession({"https://h.org/i": FakeResp(
        text='<a href="/a.pdf"></a><a href="/2024-PIT_Report.pdf"></a>')})
    new = discover(["https://h.org/i"], known, session=s)
    assert [(d.id, d.year) for d in new] == [("2024-pit-report", 2024)]


def test_download_caches_and_rejects_non_pdf(tmp_path):
    docs = [SourceDoc(id="ok", title="", url="u1"), SourceDoc(id="bad", title="", url="u2")]
    s = FakeSession({"u1": FakeResp(content=b"%PDF-1.7 data"), "u2": FakeResp(content=b"<html>")})
    assert download_all(docs, tmp_path, delay=0, session=s) == {"ok": "downloaded",
                                                                "bad": "error: not a PDF"}
    assert download_all(docs, tmp_path, delay=0, session=s)["ok"] == "cached"
    assert (tmp_path / "checksums.json").exists()
