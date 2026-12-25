#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "Install uv for isolated Python setup." >&2; exit 1; }
envdir="${AXON_VENV:-$PWD/.venv}"
if [[ ! -x "$envdir/bin/python" ]]; then
    uv venv --python "${AXON_PYTHON_VERSION:-3.13}" "$envdir"
fi
uv pip install --python "$envdir/bin/python" -r python/pyproject.toml --extra test
uv pip install --python "$envdir/bin/python" --no-deps --group python/pyproject.toml:pyrefly
if [[ "${AXON_TORCH:-cpu}" == cpu ]]; then
    uv pip install --python "$envdir/bin/python" 'torch>=2.5' --index-url https://download.pytorch.org/whl/cpu
fi
./scripts/setup-harper.sh
cargo fetch --locked --target "$(rustc -vV | sed -n 's/^host: //p')"
