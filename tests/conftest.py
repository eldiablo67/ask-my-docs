"""Shared fixtures. All tests are offline and use the fictional sample docs."""

from __future__ import annotations

from pathlib import Path

import pytest

from askmydocs.config import Config, EvalSettings, Settings
from askmydocs.embed import HashingEmbedder
from askmydocs.index import build_from_config

ROOT = Path(__file__).parent.parent
SAMPLE_DOCS = ROOT / "sample_docs"
EVAL_FILE = ROOT / "eval_questions.json"


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def sample_cfg(tmp_path) -> Config:
    return Config(
        settings=Settings(
            docs_dir=str(SAMPLE_DOCS),
            index_path=str(tmp_path / "index.json"),
            model="hashing",
        ),
        eval=EvalSettings(eval_file=str(EVAL_FILE)),
        root=tmp_path,
    )


@pytest.fixture
def sample_index(sample_cfg, embedder):
    return build_from_config(sample_cfg, embedder=embedder, log=lambda *_: None)
