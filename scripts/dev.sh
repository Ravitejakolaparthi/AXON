#!/usr/bin/env bash
set -euo pipefail
exec cargo run --locked --manifest-path "$(dirname "$0")/../Cargo.toml" -- "$@"
