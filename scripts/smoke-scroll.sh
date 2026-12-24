#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
run_dir=$(mktemp -d)
target="$run_dir"
if [[ -n "${AXON_NOTEBOOK_FIXTURES:-}" ]]; then
    target="$run_dir/mlp_batchnorm.ipynb"
    cp "$AXON_NOTEBOOK_FIXTURES/mlp_batchnorm.ipynb" "$target"
fi
AXON_HOME="$run_dir/settings" AXON_SCROLL_TEST=1 target/debug/axon "$target" 2>&1 | tee "$run_dir/scroll.log"
grep -q 'AXON SCROLL PASS' "$run_dir/scroll.log"
