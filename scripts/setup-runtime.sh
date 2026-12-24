#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
venv="$PWD/share/axon/venv"
if [[ ! -x "$venv/bin/python" ]]; then uv venv --python 3.13 "$venv"; fi
uv pip install --python "$venv/bin/python" -r share/axon/pyproject.toml
uv pip install --python "$venv/bin/python" --no-deps --group share/axon/pyproject.toml:pyrefly
if [[ "${AXON_TORCH:-cpu}" == cpu ]]; then
    uv pip install --python "$venv/bin/python" 'torch>=2.5' --index-url https://download.pytorch.org/whl/cpu
fi
