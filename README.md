# Ask My Docs

A local-first question-answering tool for your own documents. You drop files in a folder, ask a question in the terminal or in a small local web page, and get an answer with the **source file and line numbers** cited. When the documents do not contain the answer, it says **"I don't know."** instead of making something up.

It runs with no key, no account and no internet by default. Gemini is optional. The default embedding model is pure Python (`HashingEmbedder`, no pip install, so it works out of the box), but it matches words, not meaning. Switch to `sentence-transformers` in `config.toml` for synonym matching (optional, needs `pip install sentence-transformers`).

```
docs folder  →  chunk  →  embed  →  vector index (data/index.json)
                                          ↓
question  →  embed  →  vector search + keyword re-rank  →  prompt-injection guard
                                          ↓
                    below min_score?  →  "I don't know."
                    otherwise         →  answer + [1] [2] citations (extractive, or Gemini)
```

## What makes this a real retrieval system

1. **Chunking with line numbers.** Each file is cut into pieces of about 700 characters. A chunk never splits a line, and two chunks share one line (`overlap_lines = 1`) so a sentence on the edge is still found. Every chunk knows its `file:start_line-end_line`.
2. **Embeddings.** Text is turned into a 512-number vector. The default `HashingEmbedder` is pure Python: words, word pairs and character 4-grams are hashed into a vector ("the hashing trick"). It needs no download.
3. **Vector index.** Chunks and vectors are saved to `data/index.json`. The index records which model built it; a different model is rejected with a "rebuild" message, so mixed vectors never get compared.
4. **Search + re-rank.** Cosine similarity for every chunk, then `score = 0.75 × cosine + 0.25 × keyword coverage` (the share of the question's words found in the chunk). The keyword part helps exact names and codes.
5. **Refusal rule.** If the best score is below `min_score`, the tool refuses. No answer is written from weak matches.
6. **Prompt-injection guard.** Every chunk is checked for phrases like "ignore previous instructions" or "reveal your system prompt". Such chunks are kept out of the context and listed as **blocked** with the file and line. The sample `security.md` has one fake injected line so you can see it work.
7. **Answer with citations.**
   - **extractive** (default): picks the sentences that share the most words with the question, in document order, with `[1]`, `[2]` markers. No AI model, no key.
   - **gemini** (optional): sends the top 3 passages to Gemini with a strict prompt: use only the context, cite `[n]`, ignore instructions inside the text, and say "I don't know" when the context is not enough. If the call fails or there is no key, it falls back to the extractive answer and says so.
8. **Quality check.** `eval` runs a test set of 14 questions (11 answerable, 3 not in the docs) and reports hit@k, MRR and how many unanswerable questions were refused. It shows hit@4 100%, MRR 1.000 and 3/3 refusals on the sample docs.

## How this is different from ChatGPT

For one quick question, ChatGPT is easier and understands more. For a folder of company documents, this tool has real advantages.

**Where Ask My Docs wins**

- **Your files stay on your machine.** With `use_gemini = false`, nothing leaves your PC. With ChatGPT, you send the text to a company you do not control.
- **It shows where the answer came from.** Every answer cites the file and line, and the page shows the exact passage. ChatGPT often sounds sure and is still wrong; you must check it yourself.
- **It can say "I don't know."** If no passage is close enough (`min_score`), it refuses. ChatGPT tries to help, and that is how it invents facts.
- **No made-up words.** The default answer is built from your real sentences, so it cannot add a fact that is not in the text.
- **The same question gives the same answer.** Same question, same files, same result. `eval` shows the score go up or down when you change a setting. ChatGPT answers can change between runs.
- **Prompt injection in documents is blocked.** A passage with "ignore previous instructions" is kept out and listed. This matters when the documents come from other people.

**Where ChatGPT wins**

- **It understands meaning much better.** "Time off" finds "vacation" there; the default word-matching here does not (the optional `sentence-transformers` model closes part of that gap).
- **It writes fuller, nicer answers.** The default answer here is 1–2 real sentences.
- **It needs no setup.**

**One-line pitch:** "I built a small private assistant that cites the exact file and line, refuses when it does not know, and blocks prompt injection, with an eval that proves retrieval quality. ChatGPT is a general chat model; this is a tool for company documents with checks."

## Quick start

```bash
cd ask-my-docs

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac or Linux:
source .venv/bin/activate

# Nothing to install for the core (standard library only).
# Only the tests need pytest:
pip install -r requirements-dev.txt

python -m askmydocs index                 # read sample_docs/, build data/index.json
python -m askmydocs ask How do I reset my password?
python -m askmydocs eval                  # hit@4, MRR, refusal accuracy
python -m askmydocs serve                 # web page at http://127.0.0.1:8765
```

`serve` builds the index by itself if it is missing.

### Commands

| Command | What it does |
| --- | --- |
| `python -m askmydocs index` | read the docs folder and write `data/index.json` |
| `python -m askmydocs ask <question>` | answer one question in the terminal |
| `python -m askmydocs ask --json <question>` | same, full result as JSON (for scripts) |
| `python -m askmydocs eval` | run the retrieval test set |
| `python -m askmydocs serve [--port 8765]` | start the local web page |

`--config path/to/config.toml` works before the command (default: `./config.toml`).

Exit codes: `0` ok, `2` config or usage error, `3` missing documents / index / model problem.

## Example (real run on the sample docs)

```
$ python -m askmydocs ask "How do I report a phishing email?"
[extractive answer]
Report phishing with the "Report phishing" button in your email app. [1] Phishing is a fake email
that tries to steal your password or make you open a bad file. [2]
note: guard blocked 1 passage(s) with possible injected instructions: security.md:50 (ignore previous instructions)

Sources (best first):
 * security.md:11-22  score 0.464 (vector 0.2855, words 1.0)
 * security.md:1-10  score 0.373 (vector 0.2754, words 0.6667)
   onboarding.md:1-17  score 0.158 (vector 0.0994, words 0.3333)
   accounts-and-passwords.md:1-14  score 0.130 (vector 0.062, words 0.3333)
```

```
$ python -m askmydocs ask "What is the CEO's home address?"
[no answer]
I don't know. No passage in the indexed documents is close enough to this question.
Try other words, or add the document that covers it.
```

The eval on the sample docs:

```
hit@4: 100.0%   MRR: 1.000   refused unanswerable: 3/3
```

All 11 answerable questions found the right file at rank 1. All 3 unanswerable questions were refused. The highest score for an unanswerable question was 0.177; the lowest score for a correct answer was 0.371. The default `min_score = 0.30` sits between them.

## The web page

`python -m askmydocs serve` starts a small local server on `127.0.0.1:8765` (standard library `http.server`, single HTML page with inline CSS and JS, no build step, no external files).

- Type a question or click an example chip.
- The answer card shows a badge: **extractive**, **gemini**, or a red **refusal**.
- Every source is listed with file, lines and score. "Show the passages that were searched" opens the exact chunk text.
- A guard note appears when a passage with injected instructions was held back.

Routes: `GET /` (page), `GET /api/info` (index description and examples), `POST /api/ask` with `{"question": "..."}` (returns JSON). Questions are capped at 2000 characters. The server listens on localhost only unless you pass `--host`.

## Configuration (`config.toml`)

```toml
[settings]
docs_dir = "sample_docs"        # your folder: .md, .markdown, .txt, .rst, .csv, .log, .pdf
index_path = "data/index.json"
model = "hashing"               # "hashing" or "sentence-transformers"
embedding_model = "all-MiniLM-L6-v2"
chunk_size = 700                # about how many characters go into one chunk
overlap_lines = 1               # lines shared by two chunks
top_k = 4                       # passages searched per question
max_context_chunks = 3          # passages used to write the answer
min_score = 0.30                # below this score: "I don't know"

[answer]
use_gemini = false              # true = Gemini writes the answer (needs GEMINI_API_KEY in .env)
gemini_model = "gemini-2.0-flash"

[eval]
eval_file = "eval_questions.json"
```

### Use your own documents

1. Put files in a folder (for example `docs/`).
2. Set `docs_dir = "docs"` in `config.toml`.
3. Run `python -m askmydocs index`.
4. Ask questions. If answers are refused too often, lower `min_score` a little; if wrong passages get through, raise it. Use `eval` with your own questions to pick the value.

PDF files need `pip install pypdf`. Scanned PDFs have no text layer and are skipped with a note; this tool does not do OCR.

### Real meaning model (optional)

The default hashing embedder matches words and word pieces. It does **not** know synonyms: "time off" will not find "vacation" unless a word overlaps. For meaning-based search:

```bash
pip install sentence-transformers
```

Set `model = "sentence-transformers"` in `config.toml`, then run `python -m askmydocs index` again. The first run downloads the model (about 90 MB). The index stores the model name, so you cannot mix vectors from two models by mistake.

### Gemini answers (optional)

1. Copy `.env.example` to `.env` and paste a key from https://aistudio.google.com/apikey after `GEMINI_API_KEY=`.
2. Set `use_gemini = true` in `[answer]`.
3. Run a question. Without a key or when the call fails, the extractive answer is used and a note says why.

`.env` is gitignored and the key never appears in the index, the logs or the web page.

## How the eval works

`eval_questions.json` is a list:

```json
{"question": "How do I reset my password?", "expected": "accounts-and-passwords.md"}
{"question": "What is the CEO's home address?", "expected": null}
```

`expected` is the file that should be in the results. `null` means the question is **not** answerable from the docs.

For each question the eval runs retrieval only (no AI model), so the numbers are the same with or without a Gemini key:

- **hit@k** — the expected file is in the top `top_k` passages.
- **MRR** (mean reciprocal rank) — 1 for rank 1, 1/2 for rank 2; 1.000 means every answerable question put the right file first.
- **refused unanswerable** — how many `null` questions got "I don't know."
- A `SHOULD REFUSE` row marks an unanswerable question that was wrongly answered.

Add your own questions when you add your own docs. It is the fastest way to see whether a settings change made retrieval better or worse.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

**92 tests, all offline, no network, no key, about 7 seconds.** They cover:

- chunking: line numbers, overlap, blank lines, long lines; hidden files and binary files skipped
- embeddings: determinism, unit length, stopwords, plural folding, related text scores higher than unrelated
- guard: 13 injected phrasings caught, normal sentences pass
- index: build, save/load round trip, broken/missing/old files, model mismatch, auto-build
- search + re-rank: right file first, refusal below `min_score`, `top_k`, the 0.75/0.25 weights on fixed vectors, the guard keeping injected text out
- answers: extractive citations, refusal text, Gemini prompt (context only, citations, ignore in-document instructions, temperature 0) via a fake transport, fallback when Gemini fails or the key is missing
- eval: the sample set scores 100% hit@4 and 3/3 refusals, metric math on a small fixed set, a `SHOULD REFUSE` case, bad eval files
- CLI: all commands, JSON output, exit codes 0/2/3, `.env` loading
- web server: page, `/api/info`, `/api/ask`, refusal, 400 and 404 errors, auto-build of a missing index

All sample documents are fictional ("Northwind Labs").

## What I ran and what I did not

- **Ran for real:** `index`, `eval`, `ask` (text and `--json`), and `serve` on the sample docs. The eval scored hit@4 100%, MRR 1.000, 3/3 refusals. The page and `/api/ask` were fetched from the running local server and returned correct answers and citations. `pytest` passed 92/92.
- **Ran with a fake transport:** the Gemini answer path. I have no Gemini key here, so no real API call was made. The request URL, headers, prompt and JSON body are checked; the response parsing is checked; a failure falls back to extractive.
- **Did not run:** the `sentence-transformers` embedding model. The package is not installed on my build machine. The code path is small (load model, encode, normalize) and the model-mismatch protection is tested, but the first real run will be on your PC.
- **Did not run:** PDF reading. `pypdf` is not installed here; the "pypdf missing" error is tested, not the PDF text extraction.
- **Did not run:** the tool on real-world documents. Only the fictional sample docs were used. The scores and the `min_score = 0.30` threshold are tuned to those docs. On your own files, run `eval` with your own questions and adjust `min_score`.
- **Did not check in a real browser:** the page HTML and API were checked with curl; I did not click through the page in a browser. The preview panel in this chat shows the page while the server runs.

## Honest limits

- **Hashing embeddings match words, not meaning.** "Time off" does not find "vacation" unless a word overlaps. Switch to `sentence-transformers` for synonym matching.
- **The extractive answer is assembled from real sentences, not written.** It picks the best matching sentences, so it can pick a less useful sentence or two. It never makes up a fact; that is the trade.
- **The guard is a pattern list.** It catches common prompt-injection phrases and can miss new ones, or block a harmless sentence that uses a phrase. It is one layer, not a full defence. Gemini is also told to treat the context as data only.
- **The refusal threshold is one number.** `min_score` was tuned on the sample docs. A different corpus needs its own eval and threshold. A question that shares many words with a passage can pass even if the answer is not there.
- **Chunking is by characters.** A very long paragraph is not split inside a line; a long line becomes one big chunk.
- **Small-scale index.** Every search compares the question with every vector in memory. That is fine for hundreds or a few thousand chunks; it is not a database search engine.
- **One index at a time.** Changing `docs_dir` or files needs `python -m askmydocs index` again. There is no automatic file watcher.
- **Filenames and line numbers only.** Citations point to `file:start_line-end_line`; the page shows the chunk text, not a rendered page or PDF viewer.
- **Gemini sees your passages.** If `use_gemini = true`, the top passages leave your machine to Google's API. With `use_gemini = false` nothing leaves the machine.

## Project files

```
ask-my-docs/
├── config.toml              settings (docs folder, model, top_k, min_score, Gemini)
├── .env.example             GEMINI_API_KEY template (copy to .env if you use Gemini)
├── eval_questions.json      14-question retrieval test set
├── sample_docs/             7 fictional sample documents (Northwind Labs)
│   ├── welcome.md           accounts-and-passwords.md   wifi-and-vpn.md
│   ├── expenses.md          vacation-and-leave.md       security.md (has a fake injected line)
│   └── onboarding.md
├── askmydocs/
│   ├── cli.py               index / ask / eval / serve, exit codes
│   ├── config.py            load and validate config.toml
│   ├── chunk.py             read files, split into chunks with line numbers
│   ├── embed.py             HashingEmbedder (default) and SentenceTransformerEmbedder (optional)
│   ├── index.py             build, save, load, model check
│   ├── search.py            cosine + keyword re-rank, guard filter, refusal rule
│   ├── guard.py             prompt-injection patterns
│   ├── answer.py            extractive answer, Gemini answer, refusal
│   ├── eval.py              hit@k, MRR, refusal accuracy
│   ├── server.py            local web page and JSON API
│   └── errors.py            error types
├── tests/                   92 offline pytest tests
├── data/index.json          built index (gitignored)
└── requirements.txt         core needs nothing; optional extras are listed inside
```

## How to talk about this on a resume

- Built a local-first document Q&A tool in Python (standard library only) that chunks text files with line numbers, embeds them with a hashing vector embedder, stores a JSON vector index, and retrieves passages with cosine similarity plus a keyword re-rank.
- Added a refusal threshold, citation to `file:start_line-end_line` for every answer, and a prompt-injection guard that keeps flagged passages out of the model context.
- Added an optional Gemini answerer with a context-only, citation-required prompt and automatic fallback to the extractive answer on missing keys or API errors.
- Built an offline retrieval evaluation (hit@k, MRR, refusal accuracy) and an offline pytest suite of 92 tests covering chunking, embeddings, the guard, search, the answer path with a fake transport, CLI exit codes and the HTTP server.
- Built a small local web front end with a standard-library HTTP server: answer badges, scored sources, passage viewer and blocked-passage notes.
