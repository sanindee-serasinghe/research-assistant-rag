# Security policy

## Supported code

Phase 1 is the only published code. Fixes belong on the `main` branch.

## Reporting a vulnerability

Please do not open a public GitHub issue for a security problem. Do not paste API keys, `.env` contents, or text from private PDFs into an issue, a pull request, or a commit.

Use GitHub private vulnerability reporting (the repository **Security** tab, then **Report a vulnerability**). If that action is missing, enable private vulnerability reporting in the repository settings. There is no separate security email for this project.

If a key was committed, revoke it at the provider and create a new one. Deleting the file in a later commit does not remove it from git history.

## Secrets in this repository

- Real keys belong in `.env` or in the process environment, never in git.
- `.env.example` has empty placeholders. It is the only env file that should be committed.
- CI for phase 1 is not given an API key. Tests are written to pass without one.

## Threat model

The short version of what this project has to worry about, and what later phases will do about each item, is in [docs/architecture.md](docs/architecture.md#threat-model).

Phase 1 does not parse PDFs and does not call an LLM. The controls that exist now are configuration validation, `SecretStr`, log and page redaction, `.gitignore`, and the gitleaks and CodeQL workflows.
