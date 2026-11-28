# Research assistant

A small research assistant for reading your own PDFs. You upload papers, ask questions, and get an answer that names the file and the page it used. The project is built for learning retrieval-augmented generation (RAG) without a paid API.

**Status: phase 2 of 9.** The app checks configuration, accepts PDFs, and shows how each file was split into chunks. Searching those chunks and generating an answer are planned. They are not built yet.

## Problem

Papers pile up as PDFs. Finding the paragraph that states a method, a number, or a disagreement means searching by eye or pasting a whole paper into a chat. Pasting is slow, and it sends the document to whoever runs that chat. This assistant is meant to keep the files on your machine, retrieve the relevant pages, and show where the answer came from.

## Planned features

Done:

- [x] Project layout, typed configuration, logging, and a provider page (phase 1)
- [x] A choice of free LLM providers: Gemini, Groq, or local Ollama (phase 1)
- [x] Tests and CI that run with no API key and no network (phase 1)
- [x] Extract text from uploaded PDFs, keeping the filename, page number, and a content hash (phase 2)
- [x] Split that text into overlapping chunks, without crossing a page boundary (phase 2)

Planned, not built:

- [ ] Embed the chunks locally and store them in Chroma (phase 3)
- [ ] Answer a question from the retrieved chunks (phase 4)
- [ ] Cite the real filename and page (phase 5)
- [ ] A full Streamlit interface for upload and chat (phase 6)
- [ ] Summarise, compare, and extract findings across papers (phase 7)
- [ ] Evaluate retrieval and answers: Precision@K, Recall@K, MRR, faithfulness, citation accuracy, and latency (phase 8)
- [ ] Final polish and a written account of what the evaluation showed (phase 9)

OpenAI is not a supported provider.

## Tech stack

Installed and used now:

| Piece | Role |
| --- | --- |
| Python 3.11+ | Language. CI runs 3.11 and 3.12. |
| Streamlit 1.67.0 | Upload sidebar and chunk preview. Questions wait for a later phase. |
| Pydantic 2.14.4 and pydantic-settings 2.16.3 | Typed settings, documents, pages, and chunks. |
| python-dotenv 1.2.4 | Reads a local `.env` file. |
| PyMuPDF 2.2 | PDF text with page numbers. AGPL-3.0. See the architecture notes. |
| langchain-text-splitters 1.2.0 | Recursive splitter. The fixed-size splitter is our own. |
| pytest 9.2.0 and Ruff 0.17.6 | Tests and lint. Development extra only. |

Planned for later phases, and **not installed yet**:

| Piece | Role | Phase |
| --- | --- | --- |
| sentence-transformers | Local embeddings | 3 |
| ChromaDB | Local vector store | 3 |
| LangChain orchestration | Wiring retrieval to the LLM | 4 |
| Gemini, Groq, or Ollama clients | The configurable free LLM | 4 |

Why these, and what was considered instead, is in [docs/architecture.md](docs/architecture.md). Walkthroughs: [phase 1](docs/learning/phase-01.md), [phase 2](docs/learning/phase-02.md).

## Setup

You need Python 3.11 or 3.12. The commands below create a virtual environment in `.venv`, then install the app and the dev tools from `pyproject.toml`.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Command Prompt uses `.venv\Scripts\activate.bat` instead of `Activate.ps1`.

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

`.env` is gitignored. Do not commit it, and do not put a real key in `.env.example`.

### Choose a free provider

Pick one. The page will name the provider and the model. It will not show the key. You can upload PDFs without calling the model.

**Gemini (default).** Free tier, key required.

1. Open [Google AI Studio](https://aistudio.google.com/apikey) and create an API key.
2. In `.env`, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` to that key.
3. The default model id is `gemini-3.5-flash-lite`. Check [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) before you rely on it: free-tier names and limits change, and Google says free-tier prompts may be used to improve their products.

**Groq.** Free tier, key required. Requests go to Groq, not to OpenAI.

1. Open the [Groq console](https://console.groq.com/keys) and create an API key.
2. In `.env`, set `LLM_PROVIDER=groq` and `GROQ_API_KEY` to that key.
3. The default `GROQ_MODEL` is `openai/gpt-oss-20b`. That string is Groq's id for an open-weight model on Groq. Read Groq's current data policy before you send a private paper there.

**Ollama.** Local, no key.

1. Install [Ollama](https://ollama.com) and run `ollama pull llama3.2`.
2. In `.env`, set `LLM_PROVIDER=ollama`. Leave the API keys empty.
3. The default address is `http://127.0.0.1:11434`. If you point `OLLAMA_BASE_URL` at another machine, the prompt goes there.

The app does not call the model. A key is validated only so that later phases start from a configuration that can work. If you skip `.env`, the page still starts and tells you that Gemini needs a key. Set `LLM_PROVIDER=ollama` if you want to upload PDFs with no key at all.

### Run

From the repository root, with the virtual environment active:

```bash
streamlit run app.py
```

Streamlit prints a local URL, usually <http://localhost:8501>. The page should say **Setup is complete** and name the provider. Upload one or more PDFs in the sidebar. Each file shows its page count and chunk count. A blank or scanned page is a warning, not a crash. The same file bytes are skipped the second time. If configuration is invalid, the page lists the problems and does not print the key. Refreshing the browser drops the uploads. They are not written to disk.

```bash
pytest
ruff check .
ruff format --check .
```

`pytest` does not need an API key and does not use the network.

## Layout

```text
app.py                         Streamlit page: provider, upload, chunk preview
src/research_assistant/        config, logging, PDF extraction, chunking
prompts/                       empty until phase 4
evaluation/                    empty until phase 8
tests/                         unit tests, including PDFs built in memory
docs/architecture.md           target design, libraries, threat model, roadmap
docs/learning/phase-01.md      walkthrough of setup
docs/learning/phase-02.md      walkthrough of extraction and chunking
```

The package is `research_assistant` inside `src/`, not a package named `src`. The import then reads `from research_assistant.config import Settings`, and tests import the package rather than whatever file happens to sit on the path. The reason is written up in the phase 1 notes.

## Security

See [SECURITY.md](SECURITY.md) for how to report a problem, and the threat-model section of [docs/architecture.md](docs/architecture.md) for prompt injection, data sent to LLM APIs, malicious PDFs, and key exposure. Keys stay in `.env`. Uploads are checked for size, the `%PDF` header, encryption, and page count before their text is kept. The page and the logs do not print the key or the raw file. CI runs Ruff, pytest, CodeQL, and gitleaks.

## Roadmap

| Phase | What it adds | State |
| --- | --- | --- |
| 1 | Setup, configuration, CI, docs | On main |
| 2 | PDF processing and chunking | This repository |
| 3 | Embeddings and Chroma | Planned |
| 4 | RAG and the configurable LLM | Planned |
| 5 | Filename and page citations | Planned |
| 6 | Streamlit UI | Planned |
| 7 | Summarise, compare, extract | Planned |
| 8 | Evaluation metrics | Planned |
| 9 | Final write-up and polish | Planned |

## Licence

MIT. Copyright 2026 Sanindee Serasinghe. See [LICENSE](LICENSE).
