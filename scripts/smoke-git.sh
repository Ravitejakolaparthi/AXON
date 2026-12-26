#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
work=$(mktemp -d)
export AXON_HOME="$work/settings" AXON_GIT_TEST=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
target/debug/axon "$work" 2>&1 | tee "$work/git.log"
grep -q 'AXON GIT PASS' "$work/git.log"
