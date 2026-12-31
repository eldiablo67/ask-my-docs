"""A small local web page for Ask My Docs. Standard library only.

Routes:
    GET  /            the page
    GET  /api/info    index description and example questions
    POST /api/ask     {"question": "..."} -> the Answer as JSON
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .answer import ask
from .config import Config
from .embed import Embedder
from .index import describe, ensure_index

EXAMPLES = [
    "How do I reset my password?",
    "What is the guest Wi-Fi network name?",
    "How much can I spend on a laptop?",
    "How many vacation days do I get?",
    "Who is the CEO's home address?",
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ask My Docs</title>
<style>
  :root { --bg:#0b1220; --panel:#121b2e; --line:#22304a; --text:#e6edf7; --muted:#8ea0bd;
          --teal:#2dd4bf; --amber:#fbbf24; --red:#f87171; --chip:#1a2740; }
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; background:radial-gradient(1200px 600px at 50% -10%, #17304a 0%, var(--bg) 60%);
         color:var(--text); font:16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 820px; margin: 0 auto; padding: 40px 20px 60px; }
  h1 { margin:0; font-size: 34px; letter-spacing:-0.02em; }
  h1 span { color: var(--teal); }
  .sub { color:var(--muted); margin: 6px 0 26px; }
  form { display:flex; gap:10px; }
  input[type=text] { flex:1; padding:14px 16px; border-radius:12px; border:1px solid var(--line);
                     background:var(--panel); color:var(--text); font-size:16px; outline:none; }
  input[type=text]:focus { border-color: var(--teal); }
  button { padding: 14px 22px; border:0; border-radius:12px; background:var(--teal); color:#06221e;
           font-weight:700; font-size:16px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
  .chips { display:flex; flex-wrap:wrap; gap:8px; margin:14px 0 26px; }
  .chip { background:var(--chip); color:var(--muted); border:1px solid var(--line); padding:6px 12px;
          border-radius:999px; font-size:13px; cursor:pointer; }
  .chip:hover { color:var(--text); border-color:var(--teal); }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:20px 22px; margin-top:16px; }
  .badge { display:inline-block; font-size:12px; font-weight:700; letter-spacing:.04em; text-transform:uppercase;
           padding:3px 9px; border-radius:999px; margin-right:8px; }
  .badge.extractive { background:#143a36; color:var(--teal); }
  .badge.gemini { background:#2a2350; color:#c4b5fd; }
  .badge.refusal { background:#3a2224; color:var(--red); }
  .q { color:var(--muted); margin:0 0 8px; font-size:14px; }
  .a { margin:0; font-size:17px; }
  .note { color:var(--amber); font-size:13px; margin:10px 0 0; }
  .sources { margin-top:18px; }
  .sources h2 { font-size:13px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin:0 0 8px; }
  .src { display:flex; gap:12px; align-items:baseline; padding:9px 0; border-top:1px solid var(--line); flex-wrap:wrap; }
  .src .file { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:13px; color:var(--teal); }
  .src .lines { color:var(--muted); font-size:13px; }
  .src .score { margin-left:auto; color:var(--muted); font-size:12px; white-space:nowrap; }
  .bar { height:4px; width:100%; background:#1c2940; border-radius:99px; overflow:hidden; margin-top:4px; }
  .bar > i { display:block; height:100%; background:var(--teal); }
  details { margin-top:12px; }
  summary { cursor:pointer; color:var(--muted); font-size:13px; }
  pre { white-space:pre-wrap; font-size:13px; color:#c7d4e8; background:#0d1626; border:1px solid var(--line);
        border-radius:10px; padding:10px 12px; margin:8px 0 0; }
  footer { color:var(--muted); font-size:12px; margin-top:30px; text-align:center; }
  .hidden { display:none; }
</style>
</head>
<body>
<main>
  <h1>Ask <span>My Docs</span></h1>
  <p class="sub">Answers from your own files, with the source file and line cited. Refuses when the answer is not there.</p>
  <form id="f">
    <input id="q" type="text" placeholder="Ask a question about your documents..." autocomplete="off" autofocus>
    <button id="b" type="submit">Ask</button>
  </form>
  <div class="chips" id="chips"></div>
  <div id="out"></div>
  <footer id="info"></footer>
</main>
<script>
const out = document.getElementById('out');
const qEl = document.getElementById('q');
const bEl = document.getElementById('b');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function render(d) {
  const badge = `<span class="badge ${esc(d.answerer)}">${esc(d.answerer)}</span>`;
  let html = `<div class="card"><p class="q">${badge}${esc(d.question)}</p><p class="a">${esc(d.answer)}</p>`;
  for (const n of (d.notes || [])) html += `<p class="note">${esc(n)}</p>`;
  if ((d.sources || []).length) {
    html += `<div class="sources"><h2>Sources</h2>`;
    for (const s of d.sources) {
      const pct = Math.max(0, Math.min(100, Math.round(s.score * 100)));
      html += `<div class="src"><span class="file">${esc(s.file)}</span><span class="lines">lines ${s.start_line}-${s.end_line}</span>
        <span class="score">score ${s.score.toFixed(3)}</span><div class="bar"><i style="width:${pct}%"></i></div></div>`;
    }
    html += `</div><details><summary>Show the passages that were searched</summary>`;
    for (const s of d.sources) html += `<pre><b>${esc(s.file)}:${s.start_line}-${s.end_line}</b>  cos ${s.cos}  words ${s.coverage}\n${esc(s.text)}</pre>`;
    html += `</details>`;
  }
  html += `</div>`;
  out.innerHTML = html;
}

async function askQuestion(question) {
  if (!question.trim()) return;
  qEl.value = question;
  bEl.disabled = true;
  out.innerHTML = `<div class="card"><p class="q">Searching...</p></div>`;
  try {
    const r = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question})});
    const d = await r.json();
    if (!r.ok) { out.innerHTML = `<div class="card"><p class="a">${esc(d.error || 'Error')}</p></div>`; return; }
    render(d);
  } catch (e) {
    out.innerHTML = `<div class="card"><p class="a">Could not reach the local server. Is it still running?</p></div>`;
  } finally { bEl.disabled = false; qEl.focus(); }
}

document.getElementById('f').addEventListener('submit', e => { e.preventDefault(); askQuestion(qEl.value); });
fetch('/api/info').then(r => r.json()).then(info => {
  const chips = document.getElementById('chips');
  for (const ex of info.examples) {
    const c = document.createElement('button');
    c.type = 'button'; c.className = 'chip'; c.textContent = ex;
    c.onclick = () => askQuestion(ex);
    chips.appendChild(c);
  }
  document.getElementById('info').textContent = info.description;
});
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "AskMyDocs/1.0"

    def log_message(self, fmt, *args):  # quiet by default; flip server.verbose to see requests
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: dict) -> None:
        self._send(code, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/info":
            self._json(200, {"description": describe(self.server.index), "examples": EXAMPLES})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path != "/api/ask":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 50_000:
            self._json(400, {"error": "send JSON: {\"question\": \"...\"}"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(400, {"error": "invalid JSON"})
            return
        question = payload.get("question") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip():
            self._json(400, {"error": "question is required"})
            return
        if len(question) > 2000:
            self._json(400, {"error": "question is too long (max 2000 characters)"})
            return
        try:
            answer = ask(self.server.cfg, self.server.index, self.server.embedder, question.strip())
        except Exception as exc:  # keep the server up and say what went wrong
            self._json(500, {"error": f"internal error: {exc}"})
            return
        self._json(200, answer.as_dict())


def make_server(
    cfg: Config,
    host: str = "127.0.0.1",
    port: int = 8765,
    index: dict | None = None,
    embedder: Embedder | None = None,
    log=print,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    """Create the server. The index is loaded (or built) once and shared."""
    if index is None or embedder is None:
        index, embedder = ensure_index(cfg, embedder=embedder, log=log)
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.cfg = cfg
    httpd.index = index
    httpd.embedder = embedder
    httpd.verbose = verbose
    return httpd


def serve(cfg: Config, host: str = "127.0.0.1", port: int = 8765, log=print) -> None:
    httpd = make_server(cfg, host=host, port=port, log=log)
    real_port = httpd.server_address[1]
    print(f"Ask My Docs is running at http://{host}:{real_port}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
