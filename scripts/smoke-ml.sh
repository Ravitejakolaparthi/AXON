#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
work=$(mktemp -d)
AXON_HOME="$work/profile" AXON_ML_TEST=1 target/debug/axon "$work" 2>&1 | tee "$work/ml.log"
grep -q 'AXON ML PASS' "$work/ml.log"
