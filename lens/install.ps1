# Lens one-shot local setup (Windows PowerShell).
#   .\install.ps1          -> venv + install + tests
#   .\install.ps1 -NoTest
param([switch]$NoTest)
$ErrorActionPreference = "Stop"

Write-Host "==> Lens setup"

# 1. Check Python >= 3.10
$version = & python -c "import sys; print('.'.join(map(str, sys.version_info[:2])))" 2>$null
if (-not $version -or [version]$version -lt [version]"3.10") {
    Write-Error "Python 3.10+ required. Install from https://www.python.org/downloads/"
}
Write-Host "==> Using Python $version"

# 2. Virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "==> Creating virtual environment .venv"
    python -m venv .venv
}
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip -q

# 3. Install Lens + dependencies
Write-Host "==> Installing Lens and dependencies (torch download can take a few minutes)"
pip install -e ".[dev]" -q

# 4. Sanity check
python -c "import torch; from lens.sae.model import SparseAutoencoder; SparseAutoencoder(d_model=8, d_hidden=16); print(f'==> Sanity check OK (torch {torch.__version__})')"

# 5. Tests
if (-not $NoTest) {
    Write-Host "==> Running unit tests"
    python -m pytest -q
}

Write-Host ""
Write-Host "==> Done! Next steps:"
Write-Host "    .\.venv\Scripts\Activate.ps1"
Write-Host "    lens pipeline --config configs/tiny.yaml"
Write-Host "    lens view"
