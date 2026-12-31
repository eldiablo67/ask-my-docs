import json

from askmydocs.answer import (
    REFUSAL_TEXT,
    ask,
    build_context,
    extractive_answer,
    gemini_answer,
    split_sentences,
)
from askmydocs.search import search


def test_split_sentences_skips_headings_and_bare_titles():
    text = "# Reset a forgotten password\n\nReset a forgotten password\n\nOpen the portal now.\n- Email: help@example.test\n- Phone: extension 4357\n"
    sentences = split_sentences(text)
    assert sentences == [
        "Open the portal now.",
        "Email: help@example.test",
        "Phone: extension 4357",
    ]


def test_extractive_answer_cites_and_avoids_headings(sample_index, embedder, sample_cfg):
    hits = search(sample_index, embedder, "How do I reset my password?", top_k=4, min_score=0.30).hits
    text, citations = extractive_answer("How do I reset my password?", hits)
    assert "password" in text.lower()
    assert not text.lstrip().startswith("#")
    assert "[1]" in text
    assert citations and citations[0]["file"] == "accounts-and-passwords.md"
    assert citations[0]["start_line"] >= 1 and citations[0]["end_line"] >= citations[0]["start_line"]


def test_ask_extractive_end_to_end(sample_cfg, sample_index, embedder):
    answer = ask(sample_cfg, sample_index, embedder, "How many vacation days do I get?")
    assert answer.refused is False
    assert answer.answerer == "extractive"
    assert "15 vacation days" in answer.text
    assert answer.citations[0]["file"] == "vacation-and-leave.md"
    assert answer.hits and answer.hits[0]["score"] >= sample_cfg.settings.min_score
    # The sample security file has a fake injected line; the guard must report it and keep it out of the answer.
    assert any(b["file"] == "security.md" for b in answer.blocked)
    assert "ignore previous instructions" not in answer.text.lower()
    data = answer.as_dict()
    assert data["answer"] == answer.text and data["refused"] is False


def test_ask_refuses_unknown_question(sample_cfg, sample_index, embedder):
    answer = ask(sample_cfg, sample_index, embedder, "What is the CEO's home address?")
    assert answer.refused is True
    assert answer.answerer == "refusal"
    assert answer.text == REFUSAL_TEXT
    assert answer.text.startswith("I don't know.")
    assert answer.citations == []


def test_ask_gemini_without_key_falls_back(sample_cfg, sample_index, embedder, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = sample_cfg
    cfg.answer.use_gemini = True
    called = {"n": 0}

    def transport(url, body, headers):  # must not be called without a key
        called["n"] += 1
        raise AssertionError("no key: transport must not be called")

    answer = ask(cfg, sample_index, embedder, "How do I reset my password?", transport=transport)
    assert answer.answerer == "extractive"
    assert called["n"] == 0
    assert any("GEMINI_API_KEY is not set" in n for n in answer.notes)


def test_ask_gemini_uses_context_only_prompt(sample_cfg, sample_index, embedder, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = sample_cfg
    cfg.answer.use_gemini = True
    captured = {}

    def transport(url, body, headers):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = json.loads(body.decode("utf-8"))
        return {"candidates": [{"content": {"parts": [{"text": " Open the self-service portal [1]. "}]}}]}

    answer = ask(cfg, sample_index, embedder, "How do I reset my password?", transport=transport)
    assert answer.answerer == "gemini"
    assert answer.text == "Open the self-service portal [1]."
    assert captured["url"] == f"{cfg.answer.gemini_url}/{cfg.answer.gemini_model}:generateContent"
    assert captured["headers"]["x-goog-api-key"] == "test-key"
    generation = captured["body"]["generationConfig"]
    assert generation["temperature"] == 0.0
    prompt = captured["body"]["contents"][0]["parts"][0]["text"]
    assert "ONLY the numbered context passages" in prompt
    assert "accounts-and-passwords.md" in prompt
    assert "How do I reset my password?" in prompt
    assert "ignore previous instructions" not in prompt.lower()
    # Answers from Gemini cite the context passages that were sent.
    assert answer.citations == [
        {"file": h["file"], "start_line": h["start_line"], "end_line": h["end_line"]}
        for h in answer.hits[: cfg.settings.max_context_chunks]
    ]


def test_ask_gemini_failure_falls_back_with_note(sample_cfg, sample_index, embedder, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = sample_cfg
    cfg.answer.use_gemini = True

    def transport(url, body, headers):
        raise RuntimeError("network down")

    answer = ask(cfg, sample_index, embedder, "How do I reset my password?", transport=transport)
    assert answer.answerer == "extractive"
    assert any("Gemini call failed" in n for n in answer.notes)
    assert "password" in answer.text.lower()


def test_ask_refusal_skips_gemini(sample_cfg, sample_index, embedder, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = sample_cfg
    cfg.answer.use_gemini = True
    called = {"n": 0}

    def transport(url, body, headers):
        called["n"] += 1
        return {}

    answer = ask(cfg, sample_index, embedder, "What is the stock price today?", transport=transport)
    assert answer.refused is True
    assert called["n"] == 0


def test_gemini_answer_returns_none_on_bad_response(sample_cfg, sample_index, embedder):
    hits = search(sample_index, embedder, "How do I reset my password?", top_k=4, min_score=0.30).hits
    assert gemini_answer("q", hits[:1], sample_cfg, "k", transport=lambda u, b, h: {"nope": 1}) is None
    assert gemini_answer("q", hits[:1], sample_cfg, "k", transport=lambda u, b, h: {"candidates": [{"content": {"parts": [{"text": "  "}]}}]}) is None


def test_build_context_is_numbered(sample_index, embedder):
    hits = search(sample_index, embedder, "password", top_k=2, min_score=0.0).hits
    context = build_context(hits)
    assert context.startswith("[1] (")
    assert "\n[2] (" in context
