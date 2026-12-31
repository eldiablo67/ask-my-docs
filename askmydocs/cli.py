"""Command line: index, ask, eval, serve.

Exit codes:
    0  success
    2  config or usage error
    3  index / documents / model problem
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .answer import ask
from .config import ConfigError, load_config
from .embed import make_embedder
from .errors import EmbedderUnavailable, IndexError_
from .eval import format_report, run_eval
from .index import build_from_config, describe, ensure_index
from .server import serve


def load_env_file(path: str | Path = ".env") -> bool:
    """Load KEY=VALUE lines into os.environ. Real environment wins. Returns True if a file was read."""
    path = Path(path)
    if not path.is_file():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return True


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="askmydocs",
        description="Ask questions about your own documents. Answers cite the file and line.",
    )
    parser.add_argument("--config", default="config.toml", help="path to config.toml (default: ./config.toml)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="read the docs folder and build data/index.json")

    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question", nargs="+", help="the question")
    p_ask.add_argument("--json", action="store_true", help="print the full result as JSON")

    sub.add_parser("eval", help="run the retrieval test set and print hit rate and MRR")

    p_serve = sub.add_parser("serve", help="start the local web page")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--verbose", action="store_true", help="print each web request in the terminal")
    return parser


def _print_answer(answer) -> None:
    label = {"extractive": "extractive answer", "gemini": "Gemini answer", "refusal": "no answer"}
    print(f"[{label.get(answer.answerer, answer.answerer)}]")
    print(answer.text)
    for note in answer.notes:
        print(f"note: {note}")
    if answer.hits:
        print("\nSources (best first):")
        cited = {(c["file"], c["start_line"]) for c in answer.citations}
        for hit in answer.hits:
            mark = "*" if (hit["file"], hit["start_line"]) in cited else " "
            print(f" {mark} {hit['file']}:{hit['start_line']}-{hit['end_line']}  score {hit['score']:.3f} (vector {hit['cos']}, words {hit['coverage']})")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    load_env_file(".env")
    args = _parser().parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    try:
        embedder = make_embedder(cfg.settings.model, cfg.settings.embedding_model)

        if args.command == "index":
            index = build_from_config(cfg, embedder=embedder)
            print(f"Indexed: {describe(index)}")
            print(f"Saved: {cfg.resolve(cfg.settings.index_path)}")
            return 0

        if args.command == "ask":
            # With --json, stdout holds the JSON only, so progress notes are hidden.
            index, embedder = ensure_index(cfg, embedder=embedder, log=(lambda *_: None) if args.json else print)
            answer = ask(cfg, index, embedder, " ".join(args.question))
            if args.json:
                print(json.dumps(answer.as_dict(), indent=2))
            else:
                _print_answer(answer)
            return 0

        if args.command == "eval":
            index, embedder = ensure_index(cfg, embedder=embedder)
            report = run_eval(cfg, index, embedder)
            print(format_report(report))
            return 0

        if args.command == "serve":
            serve(cfg, host=args.host, port=args.port)
            return 0

    except EmbedderUnavailable as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 3
    except IndexError_ as exc:
        print(f"Index error: {exc}", file=sys.stderr)
        return 3
    except FileNotFoundError as exc:
        print(f"File error: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 2
