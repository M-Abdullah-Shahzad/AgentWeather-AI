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

## Local checks

```bash
ruff check .
pytest
```
