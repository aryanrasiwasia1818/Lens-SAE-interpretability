#!/usr/bin/env bash
# Lens one-shot local setup (macOS / Linux).
#   ./install.sh          -> venv + install + tests
#   ./install.sh --no-test
set -euo pipefail

echo "==> Lens setup"

# 1. Find a suitable Python (>= 3.10)
PYTHON=""
for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then
            PYTHON="$candidate"
            break
        fi
    fi
done
if [ -z "$PYTHON" ]; then
    echo "ERROR: Python 3.10+ not found. Install it from https://www.python.org/downloads/" >&2
    exit 1
fi
echo "==> Using $($PYTHON --version) ($PYTHON)"

# 2. Create and activate a virtual environment
if [ ! -d ".venv" ]; then
    echo "==> Creating virtual environment .venv"
    "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip -q

# 3. Install Lens + dependencies (torch resolves the right build automatically:
#    CUDA on Linux+NVIDIA, MPS-enabled on Apple Silicon, CPU otherwise)
echo "==> Installing Lens and dependencies (torch download can take a few minutes)"
pip install -e ".[dev]" -q

# 4. Sanity check
python - <<'EOF'
import torch
from lens.config import LensConfig
from lens.sae.model import SparseAutoencoder
sae = SparseAutoencoder(d_model=8, d_hidden=16)
device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
print(f"==> Sanity check OK  (torch {torch.__version__}, best device: {device})")
EOF

# 5. Run unit tests (skippable)
if [ "${1:-}" != "--no-test" ]; then
    echo "==> Running unit tests"
    python -m pytest -q
fi

cat <<'EOF'

==> Done! Next steps:

    source .venv/bin/activate
    lens pipeline --config configs/tiny.yaml   # laptop-friendly end-to-end run
    lens view                                  # open the feature viewer

For better features (GPU / Apple Silicon recommended):
    lens pipeline --config configs/default.yaml
EOF
