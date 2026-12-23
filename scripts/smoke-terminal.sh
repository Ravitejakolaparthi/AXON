#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
run_dir=$(mktemp -d)
shell=${AXON_TEST_SHELL:-/bin/bash}
env AXON_HOME="$run_dir/settings" XDG_CONFIG_HOME="$run_dir/config" XDG_DATA_HOME="$run_dir/data" \
    SHELL="$shell" AXON_TERMINAL_TEST=1 target/debug/axon examples/mlp.ipynb 2>&1 | tee "$run_dir/smoke.log"
grep -q 'AXON TERMINAL PASS' "$run_dir/smoke.log"
