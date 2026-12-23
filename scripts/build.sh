#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --locked -j "${CARGO_BUILD_JOBS:-4}"
