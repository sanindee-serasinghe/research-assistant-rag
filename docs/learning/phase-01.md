# Phase 1: project setup

This note is for reading the phase 1 pull request, not for learning Python from zero. You already know functions, classes, virtual environments in the abstract, and `git commit`. The aim is to see why this repository is shaped the way it is, so the later RAG phases have somewhere solid to land.

Phase 1 does not retrieve anything and does not call a model. If a file looks like it summarises a PDF, it is not finished. It is a placeholder.

## What you can run

With the virtual environment installed (`pip install -e ".[dev]"`):

```bash
streamlit run app.py
pytest
ruff check .
```

`pytest` passes with no API key and without using the network. The Streamlit page says **Setup is complete** when the settings are valid, and it names the provider. It never prints the key. If you have not created `.env` yet, the default provider is Gemini, the page stays up, and it tells you the key is missing.

## Where each file lives, and why

```text
app.py
pyproject.toml
requirements.txt
.env.example
.gitignore
LICENSE
SECURITY.md
README.md
.streamlit/config.toml
src/research_assistant/__init__.py
src/research_assistant/config.py
src/research_assistant/logging_config.py
prompts/README.md
evaluation/README.md
tests/conftest.py
tests/test_config.py
tests/test_logging.py
tests/test_app.py
docs/architecture.md
docs/learning/phase-01.md
.github/workflows/ci.yml
.github/workflows/codeql.yml
.github/workflows/gitleaks.yml
.github/dependabot.yml
```

`app.py` is the Streamlit entry point. It stays at the repository root because `streamlit run app.py` is the command people expect. The file builds a page from `Settings`. It does not know how PDFs will be parsed.

`src/research_assistant/` is the library. The UI imports it. Tests import it. Later phases add modules next to `config.py` when there is real behaviour to put in them, not before. Empty modules that pretend to embed text are worse than a missing file, because a missing file cannot be called by accident.

The package is called `research_assistant`, and it sits inside a directory called `src`. That is the "src layout". The other option was an `__init__.py` directly in `src`, which would make the import name `src`. `src` is a layout convention, not a name you want in `import src.config`. With this layout, tests and the app import `research_assistant`, and a checkout of the repository root is not itself a package that Python might import by mistake when you run a script from that directory.

`__init__.py` exports `Settings`, `LLMProvider`, and `__version__`. Importing the package does not read your key. The key is read only when something constructs `Settings()`, which the page does, and which tests do on purpose.

`config.py` is the settings object. It is the longest file in this phase because the rules live in one place: which providers exist, when a key is required, and the numeric constraints later phases will trust.

`logging_config.py` configures the `research_assistant` logger. It is not called `logging.py`. A module with that name inside the package is too easy to confuse with the standard-library `logging` module.

`prompts/README.md` and `evaluation/README.md` hold the directory in git and say which phase will fill it. Git does not track empty directories. There is no prompt text and no metric code.

`tests/conftest.py` deletes settings variables from the environment for every test. A shell that already has `GEMINI_API_KEY` must not change the result, and the tests must not send that key anywhere. They don't open a socket.

`tests/test_config.py` is the validation suite. `tests/test_logging.py` checks the redacting formatter and that `configure_logging` can be called twice (Streamlit reruns the script). `tests/test_app.py` runs the page in Streamlit's test harness and checks the visible text.

`.streamlit/config.toml` turns off usage statistics so a local run does not phone home. It does not set headless mode, so on your machine Streamlit can still open a browser.

`.github/workflows/` is CI. `.github/dependabot.yml` asks GitHub to open update pull requests. Neither file runs on your laptop unless you install the tools yourself.

`docs/architecture.md` is the design of all nine phases, including the threat model. This file is the design of phase 1 only.

## Virtual environments

A virtual environment is a directory (`.venv` here) with its own Python and its own `site-packages`. Installing Streamlit into it does not install Streamlit into Ubuntu's Python, and it does not install it into the next project you clone.

Create and use one:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

`python` after activation is the environment's Python. `which python` (or `Get-Command python` on Windows) should point inside `.venv`. If it does not, the install went somewhere else and the next error will be confusing.

The environment does not isolate the network, your home directory, or environment variables. A key exported in the shell is still visible to any program you run, including `pytest`, which is why the tests delete those variables themselves. The environment also does not hide `.env` from git. That is `.gitignore`'s job.

`.venv` is gitignored. Do not commit it. It is large, it is specific to your operating system, and anyone else can rebuild it from `pyproject.toml`.

The `-e` flag is an editable install. Python imports `research_assistant` from `src/` in this checkout, so a code change is picked up without reinstalling. `.[dev]` installs the runtime dependencies and the `dev` extra (pytest and Ruff).

## `pyproject.toml` and `requirements.txt`

`pyproject.toml` is the project definition. It says the name, the MIT licence, `requires-python = ">=3.11"`, the runtime dependencies, and the dev extra. It also configures setuptools (find the package under `src/`), pytest (`pythonpath = ["src"]`, so tests can import the package), and Ruff.

`requirements.txt` repeats the four runtime pins: Streamlit, Pydantic, pydantic-settings, and python-dotenv. Those versions were installed together, with pytest 9.2.0 and Ruff 0.17.6, on Python 3.12 before they were written down. A pin that has not been installed is a wish.

Why both files? `pyproject.toml` is what `pip install -e ".[dev]"` uses, and it is what a future publish step would use. `requirements.txt` is the simple list a person, or Dependabot's pip ecosystem, can read without learning optional extras. They must not drift. If you bump one, bump the other in the same commit.

Dev tools are not in `requirements.txt`. They are not needed to run the page. They are in `[project.optional-dependencies] dev`.

Libraries for later phases are not in either file. PyMuPDF, sentence-transformers, Chroma, and LangChain are described in `docs/architecture.md` with the reason they were chosen. Installing them now would make phase 1 slower to set up and would freeze versions we have not tested. An "optional extra" that nobody installs is the same risk, so they are documented instead of declared.

## Environment variables, `.env`, and keys

Configuration comes from three places, highest priority first:

1. Arguments passed to `Settings(...)`. Tests use this so they do not depend on your files.
2. Environment variables (`GEMINI_API_KEY`, `CHUNK_SIZE`, and the rest).
3. A `.env` file in the working directory, if it exists.
4. The defaults written on the class.

A missing `.env` is fine. pydantic-settings does not raise just because the file is absent. Empty values are ignored (`env_ignore_empty`), and a key that is only whitespace is treated as missing by our own check.

Copy the example, then edit the copy:

```bash
cp .env.example .env
```

`.env.example` is committed and contains blanks. `.env` is gitignored. The rule is: the file that has a real key is never the file that git tracks.

Why keys do not go in git, even in a private repository, even "just for a minute":

- Git history keeps the blob after you delete the file. A later commit does not scrub the earlier one.
- This repository is public. A push is a publication.
- CI logs, forks, and Dependabot checkouts are copies of that history.
- Gitleaks exists because people do this by accident. It is not permission to try it.

If a key is pushed, revoke it at Google or Groq and create a new one. Then remove the secret from the working tree. Cleaning history is a separate, deliberate act. Do not force-push over `main` to hide it.

`SecretStr` is the in-process version of the same idea. The real key is available through `get_secret_value()` because phase 4 will have to send it to the client library. `repr(settings)`, `str(settings)`, `model_dump(mode="json")`, the log formatter, and the Streamlit page do not show it. `SecretStr` will not save you if you log `get_secret_value()` or if you print `str(validation_error)`. Pydantic's default error string can include the values you submitted. `format_validation_errors` rebuilds the message from the field name and the text of the rule, and the page uses that. There is a test that puts a fake key into an invalid `Settings()` call and asserts the formatted message does not contain it.

Gemini and Groq require the matching key because those calls cannot succeed without one, and failing at startup is clearer than failing on the first question in phase 4. Ollama does not require a key because a local daemon does not use one. A Gemini key sitting in the environment while the provider is Ollama is ignored and still must not appear on the page. OpenAI is rejected by name. The Groq model id `openai/gpt-oss-20b` is not an OpenAI client. It is Groq's name for a model they host. That distinction is easy to miss in an interview, so it is written in `.env.example` as well.

`OLLAMA_BASE_URL` has to start with `http://` or `https://`. The check does not connect to the host. Phase 1 tests must not use the network, and a validation step that dials localhost would be a validation step that fails on a machine with nothing listening.

## What the validators are actually protecting

`CHUNK_OVERLAP` must be strictly smaller than `CHUNK_SIZE`. Overlap is the repeated tail of the previous window. If it is as long as the window, the next window starts where this one started. Chunking would not move forward. Zero overlap is allowed. It cuts on hard edges, which is a worse retrieval setup, but it is a legal one. The default is 800 and 120.

`TOP_K` must be greater than 0. It is how many chunks retrieval will hand to the model. Zero means "answer with no evidence" and is not a mode we want as a silent default.

`MAX_UPLOAD_MB` must be greater than 0. Phase 1 stores the number. Phase 2 is what will refuse the file. Storing the limit now means the UI and the parser will not invent two different limits later.

`LOG_LEVEL` has to be one of `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`.

The provider check is a model validator, not a field validator, because it looks at two fields at once. A missing `GEMINI_API_KEY` is valid when the provider is Ollama. A field validator on the key alone cannot see that.

The order inside Pydantic is: coerce types (the string `"4"` from the environment becomes the integer `4`), run field validators, then run the model validator. A non-integer `TOP_K` fails at coercion. The error formatter still prefixes `TOP_K`, so the message names the variable you set in `.env`.

## Logging

`configure_logging` attaches one stderr handler to the logger named `research_assistant`, sets `propagate` to false so the records are not also printed by the root logger, and is safe to call on every Streamlit rerun. A second call updates the level and does not add another handler.

The formatter redacts two patterns after the line is rendered: a Gemini-style key (`AIza` plus 35 characters) and a Groq-style key (`gsk_` plus a long token). That is a backstop for a mistake, not a scanner. It will not catch a key you pasted into a sentence without that shape. The page logs the provider and the model name only.

Do not log the `Settings` object "to see what happened". `str(settings)` is safe because we overrode it. `str(exc)` on a `ValidationError` is not, and that is the one people reach for in a hurry.

## The placeholder page

`streamlit run app.py` executes `app.py` as a script. `main()` runs at import, which is the normal Streamlit shape, and the tests drive the same function through `AppTest` rather than starting a browser.

Valid configuration: a success line, the provider, the model, and either `loaded` or `not used (local model)`. The expander lists chunk size, top K, the embedding model, the Chroma directory, and the upload limit. Those values are not secrets. They are there so you can see that `.env` was read.

Invalid configuration: the process stays up. The page lists the safe error strings. It does not say setup is complete.

There is a last-line guard. If the public summary ever contains the raw key, the page shows a refusal instead of the summary. The unit tests would already have failed, but the guard is in the UI path as well.

## CI, CodeQL, and gitleaks

GitHub Actions runs workflows from `.github/workflows/` on pull requests and on pushes to `main`. Nothing in those workflows pushes code. The default token is cut down with `permissions`.

`ci.yml` has two jobs. Ruff (`ruff check` and `ruff format --check`) runs on Python 3.12. Pytest runs on 3.11 and 3.12. The package claims both versions. Your laptop is one of them. CI is how the other one fails in public instead of on the night before you demo. Checkout uses `persist-credentials: false` because these jobs do not need to push.

Actions are pinned to a commit SHA, with the version tag in a comment (`actions/checkout@3d3c42e... # v7.0.1`). A tag such as `@v7` can be moved. A SHA cannot, without the attacker already being able to rewrite the action repository's history. The comment is what Dependabot uses to notice that a newer release exists.

`codeql.yml` runs GitHub's CodeQL queries for Python and for GitHub Actions. CodeQL looks for bug patterns: for example, a workflow that interpolates untrusted input into a shell, or Python patterns in the queries it ships. It does not know whether `CHUNK_OVERLAP < CHUNK_SIZE` is the rule we wanted. That is the unit test. It also does not run the app. The job's extra permission is `security-events: write`, which is what lets it upload an alert. It still cannot write repository contents. Python analysis uses `build-mode: none` because there is nothing to compile.

`gitleaks.yml` runs gitleaks 8.30.1 through `gitleaks/gitleaks-action` pinned to a SHA. Gitleaks scans commits for high-entropy secrets and for known key shapes. `.gitignore` only stops a file from being added if the person at the keyboard respects it. A secret committed once is still in history, and gitleaks looks at history. It misses low-entropy passwords and it sometimes flags a test fixture. Our fixtures are dull strings like `phase1-gemini-secret-value` so they are not secrets and not high entropy. Comments on the pull request are turned off, and the SARIF artefact upload is turned off, so the job needs `contents: read` and `pull-requests: read` and does not need a write scope. This repository belongs to a personal account, so the action does not require a gitleaks licence. An organisation account would.

`dependabot.yml` asks for weekly pull requests for pip and for GitHub Actions. Pinning without an updater means the pins rot, including security fixes. Dependabot opening a pull request is not the same as merging it. Read the diff. A major Streamlit bump can break the page even when CI is green, if CI never started the page.

None of this runs the LLM. If a future workflow wants a key, that key is a GitHub Actions secret, configured in the repository settings, not a value in the YAML. Phase 1 has no such secret and should not gain one.

## Commit messages on this branch

The phase is split so each commit is one kind of change. A reviewer can read the settings commit without the workflow noise, and `git bisect` lands on a coherent tree.

| Commit | What it contains |
| --- | --- |
| `chore: scaffold the package layout and ignore secrets` | Licence, gitignore, `.env.example`, `pyproject.toml`, `requirements.txt`, the package stub, placeholder directories |
| `feat: validate free-tier llm settings from the environment` | `config.py`, `logging_config.py`, package exports |
| `test: check settings validation without a network` | `tests/` |
| `feat: add a streamlit page that shows the provider only` | `app.py` and the Streamlit config |
| `ci: run ruff, pytest, codeql, and gitleaks` | Workflows and Dependabot |
| `docs: describe the architecture and phase 1 setup` | README, `SECURITY.md`, `docs/architecture.md`, this file |

Subjects are conventional commits: a type, then an imperative summary, present tense, no trailing stop. `feat` is user-visible behaviour. `test`, `ci`, `docs`, and `chore` are not features. The body, when there is one, says why.

## Try this

1. Run `pytest` before you create `.env`. It should pass.
2. Run `streamlit run app.py` with no `.env`. The page should stay up and ask for `GEMINI_API_KEY`.
3. Set `LLM_PROVIDER=ollama` in `.env` and reload the page. It should say setup is complete, provider `ollama`, and that the API key is not used.
4. Set `TOP_K=0`. Reload. The page should name `TOP_K` and it should not say setup is complete.
5. Put `CHUNK_OVERLAP=800` next to the default `CHUNK_SIZE=800`. Read the error. It includes both numbers, which is what you want when a future you has forgotten which file you edited.

## Interview questions

Short answers you should be able to say out loud. They match this repository, not a generic blog post.

**1. Why is the package `research_assistant` inside `src/`, rather than a package called `src`?**

`src` is a directory layout, not a module name. The import should say what the library is. Putting the package under `src/` also means the repository root is not on the import path as a package, so running a script from the checkout does not accidentally import a half-copied local folder instead of the installed package. Tests set `pythonpath = ["src"]` and CI also installs the package editable, so both routes hit the same code.

**2. Why keep both `pyproject.toml` and `requirements.txt`?**

`pyproject.toml` is the project metadata: Python version, runtime dependencies, the dev extra, and tool config. `pip install -e ".[dev]"` uses it. `requirements.txt` is the same runtime pins in a flat file that is easy to audit and that Dependabot's pip support reads cleanly. Dev tools stay in the extra because they are not needed to run the app. The two lists are duplicated on purpose and have to be updated together. They are not a lock of every transitive wheel. The pins are the direct dependencies we installed together.

**3. What does a virtual environment isolate, and what does it leave alone?**

It isolates the Python interpreter and the installed packages for this project. It does not isolate environment variables, network access, or files outside the environment, including `.env`. A key in the shell is still in the shell. Tests delete the settings variables for that reason. The environment directory is gitignored because it is rebuildable and not portable.

**4. `SecretStr` hides the key in `repr`. Why is that not enough?**

The raw value is still in memory, and several other paths print it. Pydantic's `ValidationError` string can include the submitted input. A log line that interpolates the settings object, a JSON dump, or a Streamlit widget given the whole model will leak it if you have not closed those paths. This phase masks dumps, overrides `str(Settings)`, formats validation errors without the input payload, redacts two known key shapes in log lines, and refuses to render a summary that contains the key. None of that helps if the key is committed. `.gitignore` plus gitleaks is the control for git. Revoke a key that was pushed.

**5. Why does Gemini need a key when Ollama does not, and what leaves the machine?**

Gemini and Groq are hosted. Their APIs reject anonymous calls, so a configuration that selects them without a key is already wrong. Ollama on your machine does not use a key. With Gemini or Groq, the prompt and any retrieved PDF excerpts will leave the machine in phase 4. Google's pricing page says the free tier may be used to improve their products. Ollama at `127.0.0.1` stays local, unless `OLLAMA_BASE_URL` points somewhere else, in which case the prompt goes there. Embeddings are planned to stay local either way. Phase 1 does not send anything.

**6. Why must chunk overlap be smaller than chunk size?**

Overlap is how much of the previous chunk is repeated, so a sentence that crosses the cut is still retrieved. If the overlap is greater than or equal to the chunk size, the window does not advance and chunking cannot make progress. The check is in the model validator because it compares two fields. Zero is allowed. It is a worse cut, not a broken one. The error includes both numbers so you can see the values that were actually loaded, not the values you think were loaded.

**7. `.gitignore` already excludes `.env`. What do CodeQL and gitleaks add?**

`.gitignore` is a promise the client honours when you run `git add`. It does not scan history, and it does not stop `git add -f`. Gitleaks reads the commits and looks for secrets that were added anyway. It will miss a boring password and it will not revoke a key. CodeQL is a different tool again: static queries for dangerous code and for workflow mistakes, such as an over-broad token or untrusted input in a `run` script. It does not replace pytest. Pytest checks our rules. CodeQL checks for classes of bug we did not write a test for. Unit tests do not read the workflow YAML.

**8. Why pin GitHub Actions to a commit SHA if Dependabot then tries to move them?**

A moving tag (`@v4`) means a workflow you reviewed can run different code tomorrow. A SHA is the code you reviewed. Dependabot opens a pull request when the action publishes a new release, and the pin moves only when that pull request is merged. The pin without the updater would stay on a SHA with a known bug. The updater without the pin would move underneath you. The comment with the version tag (`# v7.0.1`) is what tells Dependabot which release the SHA corresponds to.

## What this phase refused to build

No PDF parser, no chunker, no embedding model download, no Chroma directory full of data, no LangChain chain, no citation formatter, no summarise/compare/extract buttons, no Precision@K. The page is honest about that. Building any of those in this pull request would make the later phases fake, because the code would already exist without the tests and the write-up that are supposed to introduce it.
