import json
import shutil

from kcrag.cli import main


def test_parse_chunk_stats_end_to_end(tmp_path, sample_pdf, capsys):
    (tmp_path / "raw").mkdir()
    shutil.copy(sample_pdf, tmp_path / "raw" / "synthetic.pdf")
    (tmp_path / "sources.yaml").write_text(
        "documents:\n  - {id: synthetic, title: Synthetic, url: 'https://e.org/s.pdf', year: 2025}\n")
    for cmd in ("parse", "chunk", "stats"):
        main(["--data-dir", str(tmp_path), cmd])
    out = capsys.readouterr().out
    stats = json.loads(out[out.index("{"):])
    assert stats["documents"] == 1 and stats["chunks"] > 0 and stats["table_chunks"] == 1
