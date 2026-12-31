"""Read documents and cut them into overlapping chunks with line numbers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".csv", ".log"}
PDF_SUFFIXES = {".pdf"}


@dataclass
class Chunk:
    file: str
    start_line: int  # 1-based, inclusive
    end_line: int    # 1-based, inclusive
    text: str


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # optional dependency
    except ImportError as exc:
        raise ConfigError(
            f"cannot read {path.name}: PDF support needs pypdf. Run: pip install pypdf"
        ) from exc
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def read_document(path: Path) -> str:
    """Return the text of one file. PDF text is returned line by line as extracted."""
    if path.suffix.lower() in PDF_SUFFIXES:
        return _read_pdf(path).replace("\r\n", "\n").replace("\r", "\n")
    data = path.read_bytes()
    if b"\x00" in data[:2048]:
        raise UnicodeDecodeError("utf-8", data, 0, 1, "binary file")
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def list_document_files(docs_dir: Path) -> list[Path]:
    """All readable files under docs_dir, sorted, skipping hidden files and folders."""
    if not docs_dir.is_dir():
        raise ConfigError(f"docs folder not found: {docs_dir}")
    found: list[Path] = []
    for root, dirs, files in os.walk(docs_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            path = Path(root) / name
            if path.suffix.lower() in TEXT_SUFFIXES | PDF_SUFFIXES:
                found.append(path)
    return found


def chunk_text(text: str, chunk_size: int = 700, overlap_lines: int = 1, file: str = "") -> list[Chunk]:
    """Cut text into chunks of about chunk_size characters.

    A chunk never splits a line. Each chunk after the first starts
    `overlap_lines` lines before the previous chunk ended, so a sentence
    on the edge of a chunk is still found. Blank-only chunks are skipped.
    """
    lines = text.split("\n")
    chunks: list[Chunk] = []
    start = 0
    total = len(lines)

    while start < total:
        # Skip leading blank lines.
        while start < total and not lines[start].strip():
            start += 1
        if start >= total:
            break

        end = start
        length = 0
        while end < total:
            line_len = len(lines[end]) + 1
            if end > start and length + line_len > chunk_size:
                break
            length += line_len
            end += 1

        body = "\n".join(lines[start:end]).strip()
        if body:
            chunks.append(Chunk(file=file, start_line=start + 1, end_line=end, text=body))

        if end >= total:
            break
        next_start = max(start + 1, end - overlap_lines)
        start = next_start
    return chunks


def load_chunks(docs_dir: Path, chunk_size: int = 700, overlap_lines: int = 1) -> tuple[list[Chunk], list[str]]:
    """Read every document in docs_dir. Returns (chunks, warnings)."""
    chunks: list[Chunk] = []
    warnings: list[str] = []
    for path in list_document_files(docs_dir):
        rel = path.relative_to(docs_dir).as_posix()
        try:
            text = read_document(path)
        except ConfigError:
            raise
        except Exception as exc:  # unreadable file: skip it and say why
            warnings.append(f"skipped {rel}: {exc}")
            continue
        if not text.strip():
            warnings.append(f"skipped {rel}: no text found")
            continue
        chunks.extend(chunk_text(text, chunk_size=chunk_size, overlap_lines=overlap_lines, file=rel))
    return chunks, warnings
