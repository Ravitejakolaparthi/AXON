#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
prefix="${PREFIX:-$HOME/.local}"
if [[ "${AXON_STAGE_ONLY:-0}" != 1 ]]; then
    AXON_VENV="$prefix/share/axon/venv" ./scripts/setup.sh
    ./scripts/build.sh
fi
install -Dm755 target/release/axon "$prefix/bin/axon"
install -Dm644 assets/axon.svg "$prefix/share/icons/hicolor/scalable/apps/axon.svg"
install -Dm644 assets/axon.desktop "$prefix/share/applications/axon.desktop"
install -Dm644 LICENSE "$prefix/share/licenses/axon/LICENSE"
install -Dm644 assets/fonts/OFL.txt assets/fonts/AUTHORS.txt assets/licenses/Alacritty-APACHE.txt -t "$prefix/share/licenses/axon"
install -Dm644 "${AXON_EXAMPLES_DIR:-examples}"/*.ipynb -t "$prefix/share/axon/examples"
