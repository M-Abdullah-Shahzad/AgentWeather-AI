# Contributing

## Branches

| Branch | Purpose | Merges from |
|---|---|---|
| `main` | Production: deployed dashboard and scheduled pipelines | `staging` only |
| `staging` | Release candidate, verified end to end | `dev` only |
| `dev` | Integration branch | `feature/*`, `fix/*`, `docs/*` |

## Workflow

```bash
git checkout dev && git pull
git checkout -b feature/<short-name>
# ...commit work...
git push -u origin feature/<short-name>
# open a PR into dev
```

1. Feature PRs target `dev`, and CI (ruff + pytest) must pass.
2. When `dev` is stable, open a PR `dev → staging` and run the pipelines manually to verify.
3. Once staging passes, open a PR `staging → main`.
4. Never push directly to `main` or `staging`.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `ci:`, `chore:`.

## Testing rules

- **Nothing is pushed if tests fail.** The `pre-push` hook in `.githooks/` runs `ruff check .` and `pytest` and blocks the push on failure. The setup script enables it (`git config core.hooksPath .githooks`).
- **Nothing is merged if tests fail.** `dev`, `staging` and `main` are protected: the CI `lint-test` check must pass, direct pushes are blocked, and the rule also applies to admins.
- Every new module ships with unit tests, and every PR fills in the **Testing** section of the PR template.

```bash
ruff check .
pytest
```
