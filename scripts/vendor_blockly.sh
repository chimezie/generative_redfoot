#!/usr/bin/env bash
# Refresh the vendored Blockly build used by the PDL editor.  Run by hand, only when upgrading.
#
# Usage: scripts/vendor_blockly.sh VERSION
#
# Downloads the `blockly` and `@blockly/field-multilineinput` npm packages of VERSION (the plugin is versioned with
# Blockly), checks each against the sha512 the registry publishes, and copies only the files the editor loads.
# Set TARBALL_DIR to a directory holding core.tgz and multi.tgz to reuse earlier downloads; they are still checked.
set -euo pipefail

version=${1:?usage: scripts/vendor_blockly.sh VERSION}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "not a release version: $version" >&2; exit 1; }

repo=$(cd "$(dirname "$0")/.." && pwd)
target="$repo/src/generative_redfoot/editor/static/vendor/blockly"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tarballs=${TARBALL_DIR:-$work}

fetch() {  # fetch NAME PACKAGE: download PACKAGE (unless present), verify it and unpack it into $work/NAME
    local name=$1 package=$2 url="https://registry.npmjs.org/$2" meta expected actual tarball
    meta=$(curl -fsS "$url/$version")
    # -I keeps Python from importing anything found beside the downloaded files
    expected=$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["dist"]["integrity"])' <<<"$meta")
    tarball=$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["dist"]["tarball"])' <<<"$meta")
    if [[ ! -f $tarballs/$name.tgz ]]; then
        curl -fsS -o "$tarballs/$name.tgz" "$tarball"
    fi
    actual="sha512-$(openssl dgst -sha512 -binary "$tarballs/$name.tgz" | base64 | tr -d '\n')"
    [[ $actual == "$expected" ]] || { echo "checksum mismatch for $package@$version" >&2; exit 1; }
    mkdir "$work/$name"
    tar -xzf "$tarballs/$name.tgz" -C "$work/$name"
}

fetch core blockly
fetch multi @blockly/field-multilineinput

rm -rf "$target"
mkdir -p "$target/msg"
cp "$work/core/package/blockly_compressed.js" "$work/core/package/LICENSE" "$target/"
cp "$work/core/package/msg/en.js" "$target/msg/"
cp -R "$work/core/package/media" "$target/media"
cp "$work/multi/package/dist/index.js" "$target/field-multilineinput.js"
cp "$work/multi/package/dist/index.js.LICENSE.txt" "$target/index.js.LICENSE.txt"

{
    echo "blockly $version"
    echo "@blockly/field-multilineinput $version"
    echo
    (cd "$target" && find . -type f ! -name VERSION | LC_ALL=C sort | xargs sha256sum)
} > "$target/VERSION"
echo "vendored Blockly $version into $target"
