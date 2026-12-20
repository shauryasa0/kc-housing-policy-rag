"""Load the source manifest and download PDFs."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml

from kcrag.schema import SourceDoc

log = logging.getLogger(__name__)
USER_AGENT = "kcrag-research-bot/0.1 (+https://github.com/shauryasa0/kc-housing-policy-rag)"
_PDF_HREF = re.compile(r"""href=["']([^"']+\.pdf)(?:[?#][^"']*)?["']""", re.IGNORECASE)


def load_manifest(path: Path) -> tuple[list[SourceDoc], list[str]]:
    data = yaml.safe_load(path.read_text())
    docs = [SourceDoc(**d) for d in data.get("documents", [])]
    ids = [d.id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate document ids in manifest: {sorted(dupes)}")
    return docs, list(data.get("index_pages", []))


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]


def extract_pdf_links(html: str, base_url: str) -> list[str]:
    """Return absolute, same-host PDF links found in an HTML page, de-duplicated in order."""
    host = urlparse(base_url).netloc
    seen: dict[str, None] = {}
    for href in _PDF_HREF.findall(html):
        url = urljoin(base_url, href)
        if urlparse(url).netloc == host:
            seen.setdefault(url, None)
    return list(seen)


def discover(index_pages: list[str], known: list[SourceDoc], session=None) -> list[SourceDoc]:
    """Crawl index pages (one level) for PDFs not already in the manifest."""
    session = session or _session()
    known_urls = {d.url for d in known}
    known_ids = {d.id for d in known}
    found: list[SourceDoc] = []
    for page in index_pages:
        try:
            resp = session.get(page, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            log.warning("skip index page %s: %s", page, exc)
            continue
        for url in extract_pdf_links(resp.text, page):
            if url in known_urls:
                continue
            stem = Path(urlparse(url).path).stem
            doc_id = slugify(stem)
            if doc_id in known_ids:
                doc_id = f"{doc_id}-{hashlib.sha1(url.encode()).hexdigest()[:6]}"
            year = _guess_year(url)
            found.append(
                SourceDoc(id=doc_id, title=stem.replace("-", " ").replace("_", " "),
                          url=url, publisher=urlparse(url).netloc, year=year)
            )
            known_urls.add(url)
            known_ids.add(doc_id)
    return found


def _guess_year(text: str) -> int | None:
    years = [int(y) for y in re.findall(r"(?<!\d)(20[0-3]\d)(?!\d)", text)]
    return max(years) if years else None


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def download_all(docs: list[SourceDoc], raw_dir: Path, delay: float = 1.0,
                 session=None) -> dict[str, str]:
    """Download each PDF to raw_dir/<id>.pdf, skipping ones already present.

    Writes raw_dir/checksums.json and returns {doc_id: status}.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = session or _session()
    sums_path = raw_dir / "checksums.json"
    sums = json.loads(sums_path.read_text()) if sums_path.exists() else {}
    status: dict[str, str] = {}
    for doc in docs:
        out = raw_dir / f"{doc.id}.pdf"
        if out.exists() and out.stat().st_size > 0:
            status[doc.id] = "cached"
            continue
        try:
            resp = session.get(doc.url, timeout=60)
            resp.raise_for_status()
        except requests.RequestException as exc:
            log.warning("download failed for %s: %s", doc.id, exc)
            status[doc.id] = f"error: {exc.__class__.__name__}"
            continue
        if not resp.content.startswith(b"%PDF"):
            status[doc.id] = "error: not a PDF"
            continue
        out.write_bytes(resp.content)
        sums[doc.id] = hashlib.sha256(resp.content).hexdigest()
        status[doc.id] = "downloaded"
        time.sleep(delay)
    sums_path.write_text(json.dumps(sums, indent=2, sort_keys=True))
    return status
