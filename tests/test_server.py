import json
import threading
import urllib.error
import urllib.request

import pytest

from askmydocs.server import make_server


@pytest.fixture
def running_server(sample_cfg, sample_index, embedder):
    httpd = make_server(sample_cfg, host="127.0.0.1", port=0, index=sample_index, embedder=embedder, log=lambda *_: None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _request(url: str, payload=None) -> tuple[int, str]:
    data = None if payload is None else (payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8"))
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def test_page_is_served(running_server):
    code, body = _request(running_server + "/")
    assert code == 200
    assert "Ask My Docs" in body
    assert "fetch('/api/ask'" in body
    assert 'id="q"' in body


def test_info_endpoint(running_server):
    code, body = _request(running_server + "/api/info")
    assert code == 200
    info = json.loads(body)
    assert "chunks from 7 file(s)" in info["description"]
    assert isinstance(info["examples"], list) and info["examples"]


def test_ask_endpoint_answers_with_sources(running_server):
    code, body = _request(running_server + "/api/ask", {"question": "How do I reset my password?"})
    assert code == 200
    data = json.loads(body)
    assert data["refused"] is False
    assert data["answerer"] == "extractive"
    assert "password" in data["answer"].lower()
    assert data["sources"] and data["sources"][0]["file"] == "accounts-and-passwords.md"
    assert data["citations"][0]["file"] == "accounts-and-passwords.md"
    assert any(b["file"] == "security.md" for b in data["blocked"])


def test_ask_endpoint_refuses_unknown(running_server):
    code, body = _request(running_server + "/api/ask", {"question": "What is the CEO's home address?"})
    assert code == 200
    data = json.loads(body)
    assert data["refused"] is True
    assert data["answer"].startswith("I don't know.")
    assert data["citations"] == []


@pytest.mark.parametrize(
    "payload, message",
    [
        (b"{not json", "invalid JSON"),
        ({"nope": "x"}, "question is required"),
        ({"question": "   "}, "question is required"),
        ({"question": "x" * 2001}, "too long"),
    ],
)
def test_ask_endpoint_bad_requests(running_server, payload, message):
    code, body = _request(running_server + "/api/ask", payload)
    assert code == 400
    assert message in json.loads(body)["error"]


def test_unknown_paths_404(running_server):
    assert _request(running_server + "/nope")[0] == 404
    assert _request(running_server + "/api/other", {"question": "hi"})[0] == 404


def test_server_builds_missing_index(tmp_path, sample_cfg, embedder):
    sample_cfg.settings.index_path = str(tmp_path / "auto_index.json")
    assert not (tmp_path / "auto_index.json").exists()
    httpd = make_server(sample_cfg, host="127.0.0.1", port=0, embedder=embedder, log=lambda *_: None)
    try:
        assert (tmp_path / "auto_index.json").is_file()
        assert len(httpd.index["chunks"]) > 0
    finally:
        httpd.server_close()
