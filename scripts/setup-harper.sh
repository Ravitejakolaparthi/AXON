#!/usr/bin/env bash
# Install a verified, private copy of the same stdio server used by zed-extensions/harper.
set -euo pipefail
cd "$(dirname "$0")/.."
version=3.4.0
arch=$(uname -m)
case "$arch" in
    x86_64) digest=d80ca6f932ee04e9bebf41b9089cad472a64978ed45d7e01283d872346e6ed70 ;;
    aarch64) digest=35ea7d28a9eb0959c804278275c6d87b4e1c4726a8255a50cfb8a88d5f1e3ed2 ;;
    *) echo "Install harper-ls on PATH for $arch" >&2; exit 1 ;;
esac
mkdir -p target/tools
archive="target/tools/harper-ls-$version-$arch.tar.gz"
verify() {
    printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status
}
work=$(mktemp -d target/tools/download.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
if [[ ! -f "$archive" ]] || ! verify "$archive"; then
    curl -fL --retry 2 "https://github.com/Automattic/harper/releases/download/v$version/harper-ls-$arch-unknown-linux-gnu.tar.gz" -o "$work/server.tar.gz"
    verify "$work/server.tar.gz" || { echo "Harper checksum mismatch" >&2; exit 1; }
    mv "$work/server.tar.gz" "$archive"
fi
tar -xzf "$archive" -C "$work" harper-ls
chmod 755 "$work/harper-ls"
mv "$work/harper-ls" target/tools/harper-ls
