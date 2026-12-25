#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features ui-smoke
work=$(mktemp -d)
export AXON_HOME="$work/settings" AXON_PROJECT_TEST=1 AXON_WRITING_TEST=1
mkdir "$AXON_HOME"
printf 'autosave_ms = 0\n' > "$AXON_HOME/settings.toml"
printf '%s' 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=' | base64 -d > "$work/plot.png"
printf '# Notes\r\n\r\n🙂 This is a sentnce.\r\n\r\n`wronng`\r\n\r\n![Plot](plot.png)\r\n' > "$work/README.MD"
target/debug/axon "$work/README.MD" 2>&1 | tee "$work/writing.log"
grep -q "AXON WRITING PASS" "$work/writing.log"
