import json

from askmydocs.cli import load_env_file, main

from conftest import EVAL_FILE, SAMPLE_DOCS


def _write_config(tmp_path, **overrides) -> str:
    settings = {
        "docs_dir": SAMPLE_DOCS.as_posix(),
        "index_path": "index.json",
        "model": "hashing",
        "chunk_size": 700,
        "overlap_lines": 1,
        "top_k": 4,
        "max_context_chunks": 3,
        "min_score": 0.30,
    }
    settings.update(overrides)
    lines = ["[settings]"]
    for key, value in settings.items():
        lines.append(f"{key} = {json.dumps(value)}")
    lines += ["", "[eval]", f"eval_file = {json.dumps(EVAL_FILE.as_posix())}", ""]
    path = tmp_path / "config.toml"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_index_then_ask_text(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path)

    assert main(["--config", cfg, "index"]) == 0
    out = capsys.readouterr().out
    assert "Indexed: " in out and "chunks from 7 file(s)" in out
    assert (tmp_path / "index.json").is_file()

    assert main(["--config", cfg, "ask", "How", "do", "I", "reset", "my", "password?"]) == 0
    out = capsys.readouterr().out
    assert "[extractive answer]" in out
    assert "Sources (best first):" in out
    assert "accounts-and-passwords.md" in out
    assert "guard blocked" in out


def test_ask_json_and_refusal(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path)
    assert main(["--config", cfg, "ask", "--json", "How", "many", "vacation", "days", "do", "I", "get?"]) == 0
    data = json.loads(capsys.readouterr().out)
    for key in ("question", "answer", "answerer", "refused", "citations", "sources", "blocked", "top_score", "notes"):
        assert key in data
    assert data["refused"] is False and data["answerer"] == "extractive"
    assert data["citations"][0]["file"] == "vacation-and-leave.md"
    # index was built automatically by ask when missing
    assert (tmp_path / "index.json").is_file()

    assert main(["--config", cfg, "ask", "What", "is", "the", "CEO's", "home", "address?"]) == 0
    out = capsys.readouterr().out
    assert "[no answer]" in out
    assert "I don't know." in out


def test_eval_command(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path)
    assert main(["--config", cfg, "eval"]) == 0
    out = capsys.readouterr().out
    assert "hit@4: 100.0%" in out
    assert "refused unanswerable: 3/3" in out


def test_missing_config_exit_2(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", "nope.toml", "index"]) == 2
    assert "Config error" in capsys.readouterr().err


def test_bad_setting_exit_2(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path, min_score=2)
    assert main(["--config", cfg, "index"]) == 2
    assert "min_score" in capsys.readouterr().err

    bad_model = tmp_path / "bad.toml"
    bad_model.write_text('[settings]\nmodel = "magic"\n', encoding="utf-8")
    assert main(["--config", str(bad_model), "index"]) == 2
    assert "model must be" in capsys.readouterr().err


def test_bad_toml_exit_2(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "bad.toml"
    path.write_text("this = = not toml", encoding="utf-8")
    assert main(["--config", str(path), "index"]) == 2
    assert "cannot parse" in capsys.readouterr().err


def test_missing_docs_folder_exit_3(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path, docs_dir=(tmp_path / "no_docs").as_posix())
    assert main(["--config", cfg, "index"]) == 3
    assert "Index error" in capsys.readouterr().err


def test_index_from_another_model_exit_3(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path)
    assert main(["--config", cfg, "index"]) == 0
    capsys.readouterr()
    index_path = tmp_path / "index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    data["model"] = "hashing-256"
    index_path.write_text(json.dumps(data), encoding="utf-8")

    assert main(["--config", cfg, "ask", "password"]) == 3
    err = capsys.readouterr().err
    assert "Index error" in err and "rebuild" in err


def test_eval_file_error_exit_codes(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg_missing = _write_config(tmp_path)
    text = (tmp_path / "config.toml").read_text(encoding="utf-8").replace(EVAL_FILE.as_posix(), (tmp_path / "missing.json").as_posix())
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    # FileNotFoundError is caught as a file error (3).
    assert main(["--config", cfg_missing, "eval"]) == 3
    assert "File error" in capsys.readouterr().err

    bad = tmp_path / "bad_eval.json"
    bad.write_text("[{oops", encoding="utf-8")
    text = (tmp_path / "config.toml").read_text(encoding="utf-8").replace((tmp_path / "missing.json").as_posix(), bad.as_posix())
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    # ValueError from a bad eval file is a usage error (2).
    assert main(["--config", cfg_missing, "eval"]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_load_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ASKDOCS_TEST_KEY", raising=False)
    monkeypatch.setenv("ASKDOCS_REAL_KEY", "real")
    env = tmp_path / ".env"
    env.write_text('# comment\nASKDOCS_TEST_KEY="from-file"\nASKDOCS_REAL_KEY=from-file\nEMPTY=\nnot a pair\n', encoding="utf-8")
    assert load_env_file(env) is True
    import os

    assert os.environ["ASKDOCS_TEST_KEY"] == "from-file"
    assert os.environ["ASKDOCS_REAL_KEY"] == "real"  # real environment wins
    assert os.environ["EMPTY"] == ""
    assert load_env_file(tmp_path / "nope.env") is False
