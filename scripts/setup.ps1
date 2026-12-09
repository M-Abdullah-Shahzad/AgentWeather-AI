# Windows environment setup: creates .venv with Python 3.13 and installs dev deps.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) { py -3.13 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
& .\.venv\Scripts\python.exe -m pip install -e . --no-deps

git config core.hooksPath .githooks
if (-not (Test-Path ".env")) { Copy-Item .env.example .env; Write-Host "Created .env - fill in your API keys." }
Write-Host "Done. Activate with: .\.venv\Scripts\Activate.ps1"
