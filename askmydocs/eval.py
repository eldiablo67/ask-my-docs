"""Quality check: does retrieval find the right passage, and does it refuse when it should?

The eval file is a JSON list:

    [
      {"question": "How do I reset my password?", "expected": "accounts-and-passwords.md"},
      {"question": "What is the CEO's home address?", "expected": null}
    ]

"expected": null means the question is NOT answerable from the documents.
Only retrieval is measured here (no AI model is called), so the result
is the same with or without a Gemini key.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Config
from .embed import Embedder
from .search import search


def load_eval_file(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"eval file not found: {path}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"eval file is not valid JSON: {path} ({exc})") from exc
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if not isinstance(data, list) or not data:
        raise ValueError(f"eval file must hold a non-empty list of questions: {path}")
    items: list[dict] = []
    for i, item in enumerate(data, start=1):
        if not isinstance(item, dict) or not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"eval item {i}: needs a non-empty 'question' string")
        expected = item.get("expected")
        if expected is not None and not isinstance(expected, str):
            raise ValueError(f"eval item {i}: 'expected' must be a file name or null")
        items.append({"question": item["question"].strip(), "expected": expected})
    return items


def run_eval(cfg: Config, index: dict, embedder: Embedder, questions: list[dict] | None = None) -> dict:
    if questions is None:
        questions = load_eval_file(cfg.resolve(cfg.eval.eval_file))

    rows: list[dict] = []
    answerable = hits = 0
    reciprocal_rank_sum = 0.0
    unanswerable = correct_refusals = 0

    for item in questions:
        result = search(index, embedder, item["question"], top_k=cfg.settings.top_k, min_score=cfg.settings.min_score)
        files = [h.chunk["file"] for h in result.hits]
        expected = item["expected"]
        row = {
            "question": item["question"],
            "expected": expected,
            "top_file": files[0] if files else None,
            "top_score": result.top_score,
            "refused": result.refused,
        }
        if expected is None:
            unanswerable += 1
            ok = result.refused
            correct_refusals += int(ok)
            row.update({"answerable": False, "hit": ok, "rank": None})
        else:
            answerable += 1
            rank = next((i + 1 for i, f in enumerate(files) if f == expected), None)
            ok = rank is not None
            hits += int(ok)
            if rank:
                reciprocal_rank_sum += 1.0 / rank
            row.update({"answerable": True, "hit": ok, "rank": rank})
        rows.append(row)

    metrics = {
        "questions": len(rows),
        "answerable": answerable,
        "hit_at_k": round(hits / answerable, 4) if answerable else None,
        "mrr": round(reciprocal_rank_sum / answerable, 4) if answerable else None,
        "unanswerable": unanswerable,
        "correct_refusals": correct_refusals,
        "refusal_accuracy": round(correct_refusals / unanswerable, 4) if unanswerable else None,
        "k": cfg.settings.top_k,
        "min_score": cfg.settings.min_score,
    }
    return {"metrics": metrics, "rows": rows}


def format_report(report: dict) -> str:
    m = report["metrics"]
    lines = [
        f"Retrieval eval - {m['questions']} question(s), top_k={m['k']}, min_score={m['min_score']}",
        "",
        f"{'result':<14} {'rank':<6} {'score':<7} {'top file':<32} question",
        "-" * 100,
    ]
    for row in report["rows"]:
        if row["expected"] is None:
            result = "REFUSED ok" if row["refused"] else "SHOULD REFUSE"
            rank = "-"
        elif row["hit"]:
            result = "hit"
            rank = str(row["rank"])
        else:
            result = "MISS"
            rank = "-"
        lines.append(
            f"{result:<14} {rank:<6} {row['top_score']:<7.3f} {(row['top_file'] or '-'):<32} {row['question']}"
        )
    lines.append("")
    hit_rate = "n/a" if m["hit_at_k"] is None else f"{m['hit_at_k'] * 100:.1f}%"
    mrr = "n/a" if m["mrr"] is None else f"{m['mrr']:.3f}"
    refuse = "n/a" if m["refusal_accuracy"] is None else f"{m['correct_refusals']}/{m['unanswerable']}"
    lines.append(f"hit@{m['k']}: {hit_rate}   MRR: {mrr}   refused unanswerable: {refuse}")
    return "\n".join(lines)
