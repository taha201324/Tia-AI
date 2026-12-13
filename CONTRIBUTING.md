# Contributing to Tia AI

Thanks for your interest in improving Tia AI. Contributions should be focused, testable, and consistent with the project's Persian-first and self-hosting goals.

## Before opening a pull request

1. Check existing issues and pull requests for related work.
2. For larger changes, open an issue first to discuss the design.
3. Keep secrets, credentials, real user data, and local `.env` files out of commits.
4. Add or update tests when behavior changes.
5. Update documentation when configuration, API behavior, or setup steps change.

## Local checks

```bash
ruff check .
ruff format --check .
pytest
```

## Pull request checklist

- [ ] The change has a clear purpose and limited scope.
- [ ] Tests cover the changed behavior.
- [ ] Lint and formatting checks pass.
- [ ] Documentation is updated where needed.
- [ ] No secrets or personal data are included.
- [ ] Security and compatibility implications are described.
