import pytest

from askmydocs.chunk import chunk_text, list_document_files, load_chunks, read_document
from askmydocs.errors import ConfigError


def test_chunk_text_keeps_line_numbers_and_overlap():
    lines = [f"Line {i} has some words in it." for i in range(1, 13)]
    text = "\n".join(lines)
    chunks = chunk_text(text, chunk_size=80, overlap_lines=1, file="a.md")

    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 2  # two lines of ~29 chars fit in 80
    for c in chunks:
        assert c.file == "a.md"
        assert 1 <= c.start_line <= c.end_line <= 12
        body = c.text.split("\n")
        assert body[0] == lines[c.start_line - 1]
        assert body[-1] == lines[c.end_line - 1]
    # The next chunk starts one line before the previous chunk ended.
    assert chunks[1].start_line == chunks[0].end_line
    # Last chunk reaches the end of the text.
    assert chunks[-1].end_line == 12


def test_chunk_text_no_overlap():
    text = "\n".join(f"Row {i} " + "x" * 40 for i in range(1, 6))
    chunks = chunk_text(text, chunk_size=60, overlap_lines=0, file="b.txt")
    assert chunks[0].end_line == 1
    assert chunks[1].start_line == 2


def test_chunk_text_skips_blank_text_and_handles_long_line():
    assert chunk_text("   \n\n\t\n", file="empty.md") == []
    long_line = "word " * 300
    chunks = chunk_text(long_line, chunk_size=100, overlap_lines=2, file="long.txt")
    assert len(chunks) == 1
    assert chunks[0].start_line == 1 and chunks[0].end_line == 1
    assert chunks[0].text == long_line.strip()


def test_chunk_text_blank_lines_between_paragraphs():
    text = "# Title\n\n\nFirst paragraph here.\n\n\n\nSecond paragraph here.\n"
    chunks = chunk_text(text, chunk_size=40, overlap_lines=0, file="p.md")
    starts = [c.start_line for c in chunks]
    assert starts == sorted(starts)
    assert all(c.text.strip() for c in chunks)
    assert chunks[0].start_line == 1


def test_load_chunks_reads_text_files_and_skips_hidden(tmp_path):
    (tmp_path / "guide.md").write_text("# Guide\n\nReset your password on the portal.\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Backup runs every night.\n", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   \n", encoding="utf-8")
    (tmp_path / ".secret.md").write_text("should not be read", encoding="utf-8")
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "deep.md").write_text("Deep note about Wi-Fi.\n", encoding="utf-8")

    chunks, warnings = load_chunks(tmp_path, chunk_size=500, overlap_lines=1)
    files = {c.file for c in chunks}
    assert files == {"guide.md", "notes.txt", "sub/deep.md"}
    assert any("empty.md" in w for w in warnings)


def test_load_chunks_skips_binary_file(tmp_path):
    (tmp_path / "data.txt").write_bytes(b"hello\x00world")
    (tmp_path / "ok.md").write_text("Good text.\n", encoding="utf-8")
    chunks, warnings = load_chunks(tmp_path)
    assert [c.file for c in chunks] == ["ok.md"]
    assert any("data.txt" in w for w in warnings)


def test_list_document_files_missing_folder(tmp_path):
    with pytest.raises(ConfigError, match="docs folder not found"):
        list_document_files(tmp_path / "nope")


def test_read_document_pdf_without_pypdf(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("pypdf"):
            raise ImportError("no pypdf here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    pdf = tmp_path / "file.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    with pytest.raises(ConfigError, match="pypdf"):
        read_document(pdf)
