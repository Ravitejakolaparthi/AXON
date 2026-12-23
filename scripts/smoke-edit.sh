#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
run_dir=$(mktemp -d)
AXON_HOME="$run_dir/settings" AXON_EDIT_TEST=1 target/debug/axon "$run_dir" 2>&1 | tee "$run_dir/edit.log"
grep -q 'AXON EDIT PASS' "$run_dir/edit.log"
