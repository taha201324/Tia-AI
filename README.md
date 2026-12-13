<p align="center">
  <img src="assets/tia-ai-banner.svg" alt="Tia AI - a Persian-first AI workspace" width="100%" />
</p>

<h1 align="center">Tia AI</h1>

<p align="center">
  <strong>A Persian-first, self-hostable AI workspace for the Tia ecosystem.</strong>
</p>

<p align="center">
  <a href="https://github.com/taha201324/tia-ai/actions/workflows/ci.yml"><img src="https://github.com/taha201324/tia-ai/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Status-foundation-7B5CFF" alt="Foundation" />
</p>

Tia AI is the AI foundation of the Tia ecosystem. The project is designed around Persian-first conversations, modular model providers, self-hosting, and a backend that can grow without depending on paid managed services.

> **Project status:** this repository currently contains the initial API foundation and development workflow. A production LLM provider, authentication, conversation storage, retrieval, and frontend integration have **not** been implemented yet.

## Goals

- Persian-first assistant experience, with multilingual support where appropriate.
- Provider-independent architecture so local and compatible model servers can be added without coupling the API to one vendor.
- Self-hosting as the default deployment direction.
- Clear separation between API, model providers, conversation storage, retrieval, and integrations.
- Tests and automated checks before changes are merged.
- No secrets, private user data, or model credentials committed to the repository.

## Current foundation

- FastAPI application with a health endpoint.
- Environment-based settings.
- Pytest test scaffold.
- Ruff linting and formatting checks.
- GitHub Actions CI for Python 3.11, 3.12, and 3.13.
- Issue and pull-request templates, contribution guidance, and security reporting instructions.

## Quick start

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
uvicorn tia_ai.main:app --reload
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
cp .env.example .env
uvicorn tia_ai.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/` | Service identity and documentation link |

No chat endpoint is exposed yet. It will be added together with a real provider adapter and tests, rather than returning demo text that could be mistaken for an AI response.

## Configuration

Copy `.env.example` to `.env`. Settings use the `TIA_AI_` prefix. Do not commit `.env`; it is ignored by Git.

## Planned architecture

See [Architecture](docs/architecture.md) for the intended boundaries and roadmap. The first provider integration should target a local or self-hosted OpenAI-compatible endpoint, with credentials supplied only through environment variables.

## Development checks

```bash
ruff check .
ruff format --check .
pytest
```

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request. Keep changes focused, include tests where behavior changes, and document any security or configuration implications.

## Security

Never commit API keys, access tokens, database passwords, session cookies, `.env` files, or real user conversations. See [SECURITY.md](SECURITY.md) for reporting instructions.

## License

No open-source license has been selected yet. Until a license is added, standard copyright applies and reuse is not automatically granted.
