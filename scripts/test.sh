#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
cargo fmt --all --check
cargo check --locked --workspace
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace
.venv/bin/ruff format --check python
.venv/bin/ruff check python
.venv/bin/ty check --python .venv python/*.py
.venv/bin/python -m pytest -q python
