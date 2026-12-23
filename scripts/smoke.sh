#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
run_dir=$(mktemp -d)
AXON_RUN_TEST=1 AXON_HOME="$run_dir" target/debug/axon examples 2>&1 | tee "$run_dir/smoke.log"
grep -q 'AXON UI PASS' "$run_dir/smoke.log"
