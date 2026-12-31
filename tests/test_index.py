import json

import pytest

from askmydocs.chunk import Chunk
from askmydocs.errors import IndexError_
from askmydocs.index import (
    build_from_config,
    build_index,
    check_model,
    chunk_id,
    describe,
    ensure_index,
    load_index,
    save_index,
)


def test_build_index_structure(embedder):
    chunks = [Chunk(file="a.md", start_line=1, end_line=2, text="Hello world"), Chunk(file="b.md", start_line=3, end_line=4, text="Other text")]
    index = build_index(chunks, embedder, built_at="2026-01-01T00:00:00+00:00")
    assert index["version"] == 1
    assert index["model"] == "hashing-512"
    assert index["dim"] == 512
    assert len(index["chunks"]) == 2
    first = index["chunks"][0]
    assert first["file"] == "a.md" and first["start_line"] == 1 and first["end_line"] == 2
    assert len(first["vector"]) == 512
    assert chunk_id(first) == "a.md:1-2"


def test_build_from_config_writes_file_and_returns_summary(sample_cfg, tmp_path, embedder):
    index = build_from_config(sample_cfg, embedder=embedder, log=lambda *_: None)
    path = tmp_path / "index.json"
    assert path.is_file()
    files = {c["file"] for c in index["chunks"]}
    assert {"welcome.md", "accounts-and-passwords.md", "wifi-and-vpn.md", "expenses.md", "vacation-and-leave.md", "security.md", "onboarding.md"} <= files
    # The index holds no key and no absolute paths.
    raw = path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw
    assert "api_key" not in raw.lower()
    text = describe(index)
    assert "chunks from 7 file(s)" in text and "hashing-512" in text


def test_save_load_roundtrip(tmp_path, embedder):
    index = build_index([Chunk(file="a.md", start_line=1, end_line=1, text="One line")], embedder, built_at="t")
    path = tmp_path / "deep" / "dir" / "index.json"
    save_index(index, path)
    assert not path.with_suffix(".json.tmp").exists()
    assert load_index(path) == index


def test_load_index_errors(tmp_path):
    with pytest.raises(IndexError_, match="index not found"):
        load_index(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexError_, match="broken"):
        load_index(broken)

    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(IndexError_, match="unknown format"):
        load_index(wrong)

    old = tmp_path / "old.json"
    old.write_text(json.dumps({"version": 0, "model": "x", "chunks": []}), encoding="utf-8")
    with pytest.raises(IndexError_, match="another version"):
        load_index(old)


def test_check_model_rejects_mixed_models(sample_index, embedder):
    from askmydocs.embed import HashingEmbedder

    check_model(sample_index, embedder)
    with pytest.raises(IndexError_, match="rebuild"):
        check_model(sample_index, HashingEmbedder(dim=256))


def test_ensure_index_builds_when_missing_then_loads(sample_cfg, tmp_path, embedder):
    messages: list[str] = []
    path = tmp_path / "index.json"
    assert not path.exists()
    index, emb = ensure_index(sample_cfg, embedder=embedder, log=messages.append)
    assert path.is_file()
    assert any("building it" in m for m in messages)
    assert emb is embedder
    again, _ = ensure_index(sample_cfg, embedder=embedder, log=messages.append)
    assert len(again["chunks"]) == len(index["chunks"])
    assert messages.count("index not found, building it from " + sample_cfg.settings.docs_dir + " ...") == 1


def test_build_from_config_needs_documents(sample_cfg, tmp_path, embedder):
    empty = tmp_path / "empty_docs"
    empty.mkdir()
    sample_cfg.settings.docs_dir = str(empty)
    with pytest.raises(IndexError_, match="no readable documents"):
        build_from_config(sample_cfg, embedder=embedder, log=lambda *_: None)
