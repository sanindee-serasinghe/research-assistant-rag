# Research assistant

A small research assistant for reading your own PDFs. You upload papers, ask questions, and get an answer that names the file and the page it used. The project is built for learning retrieval-augmented generation (RAG) without a paid API.

**Status: phase 3 of 9.** The app extracts PDFs, embeds the chunks on your machine, and stores them in a local Chroma index. You can search that index and see the closest chunks with a filename, page, and score. A written answer from a model is planned. It is not built yet.

## Problem

Papers pile up as PDFs. Finding the paragraph that states a method, a number, or a disagreement means searching by eye or pasting a whole paper into a chat. Pasting is slow, and it sends the document to whoever runs that chat. This assistant is meant to keep the files on your machine, retrieve the relevant pages, and show where the answer came from.

## Planned features

Done:

- [x] Project layout, typed configuration, logging, and a provider page (phase 1)
- [x] A choice of free LLM providers: Gemini, Groq, or local Ollama (phase 1)
- [x] Tests and CI that run with no API key and no network (phase 1)
- [x] Extract text from uploaded PDFs, keeping the filename, page number, and a content hash (phase 2)
- [x] Split that text into overlapping chunks, without crossing a page boundary (phase 2)
- [x] Embed chunks locally and store them in Chroma, then search by meaning (phase 3)

Planned, not built:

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
| Streamlit 1.67.0 | Upload, index status, and semantic search. Answers wait for phase 4. |
| Pydantic 2.14.4 and pydantic-settings 2.16.3 | Typed settings, documents, pages, and chunks. |
| python-dotenv 1.2.4 | Reads a local `.env` file. |
| PyMuPDF 2.2 | PDF text with page numbers. AGPL-3.0. See the architecture notes. |
| langchain-text-splitters 1.2.0 | Recursive splitter. The fixed-size splitter is our own. |
| sentence-transformers 6.3.0 | Local embeddings. Default model `all-MiniLM-L6-v2`. |
| ChromaDB 1.5.9 | Persistent vector index. Cosine distance. |
| PyTorch CPU wheel | Required by sentence-transformers. Install it before the project. |
| pytest 9.2.0 and Ruff 0.17.6 | Tests and lint. Development extra only. |

Planned for later phases, and **not installed yet**:

| Piece | Role | Phase |
| --- | --- | --- |
| LangChain orchestration | Wiring retrieval to the LLM | 4 |
| Gemini, Groq, or Ollama clients | The configurable free LLM | 4 |

Why these, and what was considered instead, is in [docs/architecture.md](docs/architecture.md). Walkthroughs: [phase 1](docs/learning/phase-01.md), [phase 2](docs/learning/phase-02.md), [phase 3](docs/learning/phase-03.md).

## Setup

You need Python 3.11 or 3.12. Install the CPU build of PyTorch first, then the app. If you skip that step, pip may download a CUDA build of PyTorch, which is large and unnecessary on a machine without an NVIDIA GPU. The same commands work on Windows and on macOS or Linux. CI uses them too.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Command Prompt uses `.venv\Scripts\activate.bat` instead of `Activate.ps1`.

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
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

Streamlit prints a local URL, usually <http://localhost:8501>. The page should say **Setup is complete** and name the provider. The first upload downloads `all-MiniLM-L6-v2` from Hugging Face (no key, about 90 MB) and then indexes the file into `data/chroma`. That folder is gitignored. Later runs reuse the model and the index, including after a refresh. Search shows the closest chunks with filename, page, and cosine similarity. A blank or scanned page is a warning and is not indexed. The same file bytes are skipped the second time. Removing a document deletes its vectors. If configuration is invalid, the page lists the problems and does not print the key.

```bash
pytest
ruff check .
ruff format --check .
```

`pytest` does not need an API key and does not use the network.

## Layout

```text
app.py                         Streamlit page: upload, index, semantic search
src/research_assistant/        config, PDFs, embeddings, Chroma
prompts/                       empty until phase 4
evaluation/                    empty until phase 8
tests/                         unit tests with a fake embedder; one skipped slow test
docs/architecture.md           target design, libraries, threat model, roadmap
docs/learning/phase-01.md      walkthrough of setup
docs/learning/phase-02.md      walkthrough of extraction and chunking
docs/learning/phase-03.md      walkthrough of embeddings and Chroma
```

The package is `research_assistant` inside `src/`, not a package named `src`. The import then reads `from research_assistant.config import Settings`, and tests import the package rather than whatever file happens to sit on the path. The reason is written up in the phase 1 notes.

## Security

See [SECURITY.md](SECURITY.md) for how to report a problem, and the threat-model section of [docs/architecture.md](docs/architecture.md) for prompt injection, data sent to LLM APIs, malicious PDFs, and key exposure. Keys stay in `.env`. Uploads are checked for size, the `%PDF` header, encryption, and page count. Embeddings stay on this machine. The page and the logs do not print the key or the PDF text. CI runs Ruff, pytest, CodeQL, and gitleaks. The default tests do not download a model.

## Roadmap

| Phase | What it adds | State |
| --- | --- | --- |
| 1 | Setup, configuration, CI, docs | On main |
| 2 | PDF processing and chunking | On main |
| 3 | Embeddings and Chroma | This repository |
| 4 | RAG and the configurable LLM | Planned |
| 5 | Filename and page citations | Planned |
| 6 | Streamlit UI | Planned |
| 7 | Summarise, compare, extract | Planned |
| 8 | Evaluation metrics | Planned |
| 9 | Final write-up and polish | Planned |

## Licence

MIT. Copyright 2026 Sanindee Serasinghe. See [LICENSE](LICENSE).
