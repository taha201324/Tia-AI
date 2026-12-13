# GitHub repository setup

Use this checklist when creating `taha201324/tia-ai` on GitHub.

## General

- **Repository name:** `tia-ai`
- **Description:** `Persian-first, self-hostable AI assistant backend and experimentation workspace for the Tia ecosystem.`
- **Visibility:** Public (recommended for showcasing the project; choose Private if the code or roadmap should remain private).
- **Default branch:** `main`
- **Website:** leave blank until Tia AI has its own live website or API documentation site. Do not point this field at Tia Lab because it is a separate project.
- **Topics:** `artificial-intelligence`, `ai-assistant`, `llm`, `python`, `fastapi`, `persian-nlp`, `self-hosted`, `tia`

## Features

- Issues: enabled.
- Discussions: enabled, for design proposals and community Q&A.
- Actions: enabled.
- Projects: optional; leave disabled until there is a real project board to maintain.
- Wiki: disabled; keep maintained documentation in `/docs` so it is versioned with the code.

## Security and Actions

- Keep Actions' default `GITHUB_TOKEN` permissions read-only.
- The included CI workflow explicitly requests only `contents: read`.
- Enable Dependabot security alerts and version updates where available.
- Enable secret scanning and push protection where available.
- Enable private vulnerability reporting where available.
- Never add model-provider keys, database passwords, API tokens, or real user conversations to repository files or Actions logs.

## Branch protection

After the first successful CI run on `main`:

1. Open **Settings → Rules → Rulesets** (or Branch protection rules, depending on the GitHub UI).
2. Add a ruleset targeting the `main` branch.
3. Require a pull request before merging.
4. Require the `quality` CI checks for Python 3.11, 3.12, and 3.13 after GitHub has reported those checks at least once.
5. Block force pushes and branch deletion.

Do not make the checks required until the first workflow run has completed successfully and the exact check names are visible.

## License

No license is included intentionally. Select a license only after deciding whether others may reuse, modify, and redistribute the code.
