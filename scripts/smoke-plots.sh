#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
work=$(mktemp -d)
export AXON_HOME="$work/profile" AXON_PLOTS_TEST=1
target/debug/axon "$work" 2>&1 | tee "$work/plots.log"
grep -q "AXON PLOTS PASS" "$work/plots.log"
