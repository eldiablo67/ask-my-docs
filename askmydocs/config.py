"""Load and validate config.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ConfigError


@dataclass
class Settings:
    docs_dir: str = "sample_docs"
    index_path: str = "data/index.json"
    model: str = "hashing"                  # "hashing" or "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 700                   # characters per chunk (approximate)
    overlap_lines: int = 1                  # lines shared with the next chunk
    top_k: int = 4                          # passages searched
    max_context_chunks: int = 3             # passages sent to the answer step
    min_score: float = 0.30                 # below this, answer "I don't know"


@dataclass
class AnswerSettings:
    use_gemini: bool = False
    gemini_model: str = "gemini-2.0-flash"
    gemini_url: str = "https://generativelanguage.googleapis.com/v1beta/models"
    gemini_timeout_seconds: int = 30


@dataclass
class EvalSettings:
    eval_file: str = "eval_questions.json"


@dataclass
class Config:
    settings: Settings = field(default_factory=Settings)
    answer: AnswerSettings = field(default_factory=AnswerSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)
    root: Path = field(default_factory=Path)

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path


def _positive_int(section: dict, key: str, default: int, minimum: int = 1) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"[{section}] {key} must be an integer >= {minimum}")
    return value


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot parse {path}: {exc}") from exc

    s = raw.get("settings", {})
    if not isinstance(s, dict):
        raise ConfigError("[settings] must be a table")
    cfg = Config(root=path.resolve().parent)

    for key in ("docs_dir", "index_path", "embedding_model"):
        value = s.get(key, getattr(cfg.settings, key))
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"[settings] {key} must be a non-empty string")
        setattr(cfg.settings, key, value.strip())

    model = s.get("model", cfg.settings.model)
    if model not in ("hashing", "sentence-transformers"):
        raise ConfigError('[settings] model must be "hashing" or "sentence-transformers"')
    cfg.settings.model = model

    cfg.settings.chunk_size = _positive_int(s, "chunk_size", cfg.settings.chunk_size, 50)
    cfg.settings.top_k = _positive_int(s, "top_k", cfg.settings.top_k, 1)
    cfg.settings.max_context_chunks = _positive_int(s, "max_context_chunks", cfg.settings.max_context_chunks, 1)

    overlap = s.get("overlap_lines", cfg.settings.overlap_lines)
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ConfigError("[settings] overlap_lines must be an integer >= 0")
    cfg.settings.overlap_lines = overlap

    score = s.get("min_score", cfg.settings.min_score)
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= float(score) <= 1:
        raise ConfigError("[settings] min_score must be a number between 0 and 1")
    cfg.settings.min_score = float(score)

    a = raw.get("answer", {})
    if not isinstance(a, dict):
        raise ConfigError("[answer] must be a table")
    use = a.get("use_gemini", cfg.answer.use_gemini)
    if not isinstance(use, bool):
        raise ConfigError("[answer] use_gemini must be true or false")
    cfg.answer.use_gemini = use
    for key in ("gemini_model", "gemini_url"):
        value = a.get(key, getattr(cfg.answer, key))
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"[answer] {key} must be a non-empty string")
        setattr(cfg.answer, key, value.strip())
    cfg.answer.gemini_timeout_seconds = _positive_int(
        a, "gemini_timeout_seconds", cfg.answer.gemini_timeout_seconds, 1
    )

    e = raw.get("eval", {})
    if not isinstance(e, dict):
        raise ConfigError("[eval] must be a table")
    eval_file = e.get("eval_file", cfg.eval.eval_file)
    if not isinstance(eval_file, str) or not eval_file.strip():
        raise ConfigError("[eval] eval_file must be a non-empty string")
    cfg.eval.eval_file = eval_file.strip()

    return cfg
