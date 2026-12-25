#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
work=$(mktemp -d)
AXON_HOME="$work/settings" AXON_EDIT_TEST=1 AXON_RECOVERY_TEST=1 target/debug/axon "$work" 2>&1 | tee "$work/recovery.log"
grep -q 'AXON RECOVERY PASS' "$work/recovery.log"
