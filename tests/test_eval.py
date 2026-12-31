import json

import pytest

from askmydocs.chunk import Chunk
from askmydocs.eval import format_report, load_eval_file, run_eval
from askmydocs.index import build_index


def test_sample_eval_set_passes(sample_cfg, sample_index, embedder):
    report = run_eval(sample_cfg, sample_index, embedder)
    metrics = report["metrics"]
    assert metrics["questions"] == 14
    assert metrics["answerable"] == 11
    assert metrics["unanswerable"] == 3
    assert metrics["hit_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["correct_refusals"] == 3
    assert metrics["refusal_accuracy"] == 1.0
    for row in report["rows"]:
        if row["expected"] is None:
            assert row["refused"] is True
        else:
            assert row["rank"] == 1, row["question"]
            assert row["top_file"] == row["expected"]


def test_run_eval_metrics_math(sample_cfg, embedder):
    chunks = [
        Chunk(file="a.md", start_line=1, end_line=1, text="Reset your password on the self-service portal."),
        Chunk(file="b.md", start_line=1, end_line=1, text="Employees get 15 vacation days each year."),
    ]
    index = build_index(chunks, embedder, built_at="t")
    questions = [
        {"question": "How do I reset my password?", "expected": "a.md"},
        {"question": "How do I reset my password?", "expected": "missing.md"},
        {"question": "zebra quantum flux capacitor", "expected": None},
    ]
    report = run_eval(sample_cfg, index, embedder, questions=questions)
    rows = report["rows"]
    assert rows[0]["hit"] is True and rows[0]["rank"] == 1
    assert rows[1]["hit"] is False and rows[1]["rank"] is None
    assert rows[2]["refused"] is True and rows[2]["hit"] is True
    m = report["metrics"]
    assert m["questions"] == 3 and m["answerable"] == 2 and m["unanswerable"] == 1
    assert m["hit_at_k"] == 0.5
    assert m["mrr"] == 0.5  # one rank-1 hit out of two answerable questions
    assert m["correct_refusals"] == 1 and m["refusal_accuracy"] == 1.0
    assert m["k"] == sample_cfg.settings.top_k


def test_run_eval_should_refuse_failure(sample_cfg, embedder):
    chunks = [Chunk(file="a.md", start_line=1, end_line=1, text="Reset your password on the self-service portal.")]
    index = build_index(chunks, embedder, built_at="t")
    # The unanswerable question shares words with the chunk, so it is NOT refused: the eval must catch that.
    questions = [{"question": "How do I reset the portal password of another company?", "expected": None}]
    report = run_eval(sample_cfg, index, embedder, questions=questions)
    assert report["rows"][0]["refused"] is False
    assert report["metrics"]["refusal_accuracy"] == 0.0
    text = format_report(report)
    assert "SHOULD REFUSE" in text


def test_format_report_has_summary(sample_cfg, sample_index, embedder):
    text = format_report(run_eval(sample_cfg, sample_index, embedder))
    assert "hit@4: 100.0%" in text
    assert "MRR: 1.000" in text
    assert "refused unanswerable: 3/3" in text
    assert "REFUSED ok" in text


def test_load_eval_file_ok(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps({"questions": [{"question": " Q1 ", "expected": "a.md"}, {"question": "Q2", "expected": None}]}),
        encoding="utf-8",
    )
    items = load_eval_file(path)
    assert items == [{"question": "Q1", "expected": "a.md"}, {"question": "Q2", "expected": None}]


@pytest.mark.parametrize(
    "content, message",
    [
        ("{not json", "not valid JSON"),
        ("[]", "non-empty list"),
        ('[{"expected": "a.md"}]', "needs a non-empty 'question'"),
        ('[{"question": "   "}]', "needs a non-empty 'question'"),
        ('[{"question": "q", "expected": 5}]', "'expected' must be a file name or null"),
        ('{"questions": "nope"}', "non-empty list"),
    ],
)
def test_load_eval_file_errors(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_eval_file(path)


def test_load_eval_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="eval file not found"):
        load_eval_file(tmp_path / "nope.json")
