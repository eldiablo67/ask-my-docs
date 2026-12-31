"""Build, save, load and describe the vector index."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .chunk import load_chunks
from .config import Config
from .embed import Embedder, make_embedder
from .errors import ConfigError, IndexError_

INDEX_VERSION = 1


def chunk_id(chunk: dict) -> str:
    return f"{chunk['file']}:{chunk['start_line']}-{chunk['end_line']}"


def build_index(chunks: list, embedder: Embedder, built_at: str | None = None) -> dict:
    """Embed every chunk and return the index structure."""
    stored = []
    for c in chunks:
        stored.append(
            {
                "file": c.file,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "text": c.text,
                "vector": embedder.embed(f"{c.file}\n{c.text}"),
            }
        )
    return {
        "version": INDEX_VERSION,
        "model": embedder.name,
        "dim": embedder.dim,
        "built_at": built_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunks": stored,
    }


def build_from_config(cfg: Config, embedder: Embedder | None = None, log=print) -> dict:
    """Read cfg.settings.docs_dir, build the index, save it and return it."""
    embedder = embedder or make_embedder(cfg.settings.model, cfg.settings.embedding_model)
    docs_dir = cfg.resolve(cfg.settings.docs_dir)
    try:
        chunks, warnings = load_chunks(
            docs_dir, chunk_size=cfg.settings.chunk_size, overlap_lines=cfg.settings.overlap_lines
        )
    except ConfigError as exc:  # missing docs folder is a documents problem, not a bad config file
        raise IndexError_(str(exc)) from exc
    for line in warnings:
        log(f"note: {line}")
    if not chunks:
        raise IndexError_(f"no readable documents in {docs_dir}")
    index = build_index(chunks, embedder)
    save_index(index, cfg.resolve(cfg.settings.index_path))
    return index


def save_index(index: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_index(path: Path) -> dict:
    if not path.is_file():
        raise IndexError_(f"index not found: {path}. Run `python -m askmydocs index` first.")
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise IndexError_(f"index file is broken: {path} ({exc}). Run `index` again.") from exc
    if not isinstance(index, dict) or "chunks" not in index or "model" not in index:
        raise IndexError_(f"index file has an unknown format: {path}. Run `index` again.")
    if index.get("version") != INDEX_VERSION:
        raise IndexError_(f"index file is from another version: {path}. Run `index` again.")
    return index


def check_model(index: dict, embedder: Embedder) -> None:
    """An index made with one model must not be searched with another."""
    if index["model"] != embedder.name:
        raise IndexError_(
            f"index was built with model {index['model']}, but the config says {embedder.name}. "
            "Run `python -m askmydocs index` to rebuild it."
        )


def ensure_index(cfg: Config, embedder: Embedder | None = None, log=print) -> tuple[dict, Embedder]:
    """Load the index. If it is missing, build it first."""
    embedder = embedder or make_embedder(cfg.settings.model, cfg.settings.embedding_model)
    path = cfg.resolve(cfg.settings.index_path)
    if not path.is_file():
        log(f"index not found, building it from {cfg.settings.docs_dir} ...")
        index = build_from_config(cfg, embedder=embedder, log=log)
        return index, embedder
    index = load_index(path)
    check_model(index, embedder)
    return index, embedder


def describe(index: dict) -> str:
    files = sorted({c["file"] for c in index["chunks"]})
    return (
        f"{len(index['chunks'])} chunks from {len(files)} file(s). "
        f"Model: {index['model']} (dim {index['dim']}). Built: {index['built_at']}."
    )
