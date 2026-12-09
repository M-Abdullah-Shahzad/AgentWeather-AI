#!/usr/bin/env bash
# macOS/Linux environment setup: creates .venv with Python 3.13 and installs dev deps.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .venv ] || python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
.venv/bin/python -m pip install -e . --no-deps

git config core.hooksPath .githooks
[ -f .env ] || { cp .env.example .env; echo "Created .env - fill in your API keys."; }
echo "Done. Activate with: source .venv/bin/activate"
