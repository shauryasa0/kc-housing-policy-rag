"""Command-line entry point: `kcrag {discover,download,parse,chunk,stats,index,search,ask,all}`."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

import yaml

from kcrag.chunk import ChunkConfig, chunk_doc
from kcrag.parse import parse_pdf
from kcrag.schema import Chunk, ParsedDoc
from kcrag.sources import discover, download_all, load_manifest

log = logging.getLogger("kcrag")


def _paths(args):
    root = Path(args.data_dir)
    return root / "sources.yaml", root / "raw", root / "processed"


def cmd_discover(args):
    manifest, _, _ = _paths(args)
    docs, index_pages = load_manifest(manifest)
    new = discover(index_pages, docs)
    out = Path(args.data_dir) / "discovered.yaml"
    out.write_text(yaml.safe_dump({"documents": [d.model_dump() for d in new]}, sort_keys=False))
    print(f"found {len(new)} new PDFs -> {out} (review, then copy entries into sources.yaml)")


def cmd_download(args):
    manifest, raw, _ = _paths(args)
    docs, _ = load_manifest(manifest)
    status = download_all(docs, raw, delay=args.delay)
    for k, v in status.items():
        print(f"{v:>12}  {k}")


def cmd_parse(args):
    manifest, raw, processed = _paths(args)
    docs, _ = load_manifest(manifest)
    processed.mkdir(parents=True, exist_ok=True)
    n = 0
    with (processed / "documents.jsonl").open("w") as f:
        for meta in docs:
            pdf = raw / f"{meta.id}.pdf"
            if not pdf.exists():
                log.warning("missing %s (run `kcrag download`)", pdf)
                continue
            try:
                parsed = parse_pdf(pdf, meta, detect_tables=not args.no_tables)
            except Exception as exc:  # one bad PDF should not stop the run
                log.error("failed to parse %s: %s", meta.id, exc)
                continue
            f.write(parsed.model_dump_json() + "\n")
            n += 1
            print(f"parsed {meta.id}: {parsed.n_pages} pages, {len(parsed.blocks)} blocks")
    print(f"{n} documents -> {processed / 'documents.jsonl'}")


def cmd_chunk(args):
    _, _, processed = _paths(args)
    cfg = ChunkConfig(target_words=args.target_words, overlap_words=args.overlap_words)
    total = 0
    with (processed / "documents.jsonl").open() as src, \
         (processed / "chunks.jsonl").open("w") as out:
        for line in src:
            for c in chunk_doc(ParsedDoc.model_validate_json(line), cfg):
                out.write(c.model_dump_json() + "\n")
                total += 1
    print(f"{total} chunks -> {processed / 'chunks.jsonl'}")


def cmd_stats(args):
    _, _, processed = _paths(args)
    chunks = [Chunk.model_validate_json(x) for x in (processed / "chunks.jsonl").open()]
    if not chunks:
        print("no chunks")
        return
    sizes = [c.n_words for c in chunks]
    stats = {
        "documents": len({c.doc_id for c in chunks}),
        "chunks": len(chunks),
        "table_chunks": sum(c.kind == "table" for c in chunks),
        "words_median": statistics.median(sizes),
        "words_p95": sorted(sizes)[int(0.95 * (len(sizes) - 1))],
        "words_max": max(sizes),
        "unsectioned_frac": round(sum(c.section == "(front matter)" for c in chunks) / len(chunks), 3),
    }
    print(json.dumps(stats, indent=2))


def cmd_index(args):
    from kcrag.retrieve import Retriever

    _, _, processed = _paths(args)
    chunks = [Chunk.model_validate_json(x) for x in (processed / "chunks.jsonl").open()]
    r = Retriever.build(chunks, model_name=None if args.bm25_only else args.model)
    out = Path(args.data_dir) / "index"
    r.save(out)
    print(f"indexed {len(chunks)} chunks -> {out}")


def cmd_search(args):
    from kcrag.retrieve import Retriever

    r = Retriever.load(Path(args.data_dir) / "index")
    for h in r.search(args.query, k=args.k, mode=args.mode):
        c = h.chunk
        print(f"{h.rank}. [{c.chunk_id}] {c.title} p.{c.page_start} | {c.section[:60]} | {h.sources}")
        print("   " + c.text[:200].replace("\n", " "))


def cmd_ask(args):
    from kcrag.pipeline import Pipeline

    res = Pipeline(Path(args.data_dir) / "index").ask(args.query, k=args.k)
    if res.answer is None:
        print(f"Abstained (P(answerable) = {res.p_answerable:.2f})")
        return
    a = res.answer
    print(a.text + "\n")
    for c in a.citations:
        print(f"[{c.n}] {c.title}, p.{c.page_start}: \"{c.quote[:150]}\"")


def main(argv=None):
    p = argparse.ArgumentParser(prog="kcrag")
    p.add_argument("--data-dir", default="data")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover").set_defaults(fn=cmd_discover)
    d = sub.add_parser("download")
    d.add_argument("--delay", type=float, default=1.0)
    d.set_defaults(fn=cmd_download)
    pa = sub.add_parser("parse")
    pa.add_argument("--no-tables", action="store_true")
    pa.set_defaults(fn=cmd_parse)
    c = sub.add_parser("chunk")
    c.add_argument("--target-words", type=int, default=300)
    c.add_argument("--overlap-words", type=int, default=40)
    c.set_defaults(fn=cmd_chunk)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    ix = sub.add_parser("index", help="build BM25 + dense indexes")
    ix.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ix.add_argument("--bm25-only", action="store_true")
    ix.set_defaults(fn=cmd_index)
    for name, fn in (("search", cmd_search), ("ask", cmd_ask)):
        sp = sub.add_parser(name)
        sp.add_argument("query")
        sp.add_argument("-k", type=int, default=5)
        sp.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
        sp.set_defaults(fn=fn)
    a = sub.add_parser("all", help="download, parse, chunk, stats")
    a.add_argument("--delay", type=float, default=1.0)
    a.add_argument("--no-tables", action="store_true")
    a.add_argument("--target-words", type=int, default=300)
    a.add_argument("--overlap-words", type=int, default=40)
    a.set_defaults(fn=lambda a: [f(a) for f in (cmd_download, cmd_parse, cmd_chunk, cmd_stats)])
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    args.fn(args)


if __name__ == "__main__":
    main()
