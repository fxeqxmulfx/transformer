#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    echo 'Usage: fetch-sd19.sh [OUTPUT_DIR]' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
dest=${1:-"$here/data/nist-sd19"}
mkdir -p -- "$dest"
cd -- "$dest"
exec 9>.fetch.lock
flock 9
sha=b387d65249b2d0ed429cf81967d4c40a9d01ca2f7bb3931c6a36d825bc22d411
archive_bytes=1031576378
url=https://s3.amazonaws.com/nist-srd/SD19/by_class.zip
ready() { [[ -f "$1/.complete" && $(<"$1/.complete") == "$sha" ]]; }
if ready by_class && ready writer-index; then
    echo "Digits ready in $PWD/by_class"
    exit 0
fi
verify() { printf '%s  %s\n' "$sha" "$1" | sha256sum --status --check; }
if [[ ! -f by_class.zip ]]; then
    bytes=0
    if [[ -f by_class.zip.part ]]; then
        bytes=$(stat -c %s by_class.zip.part)
    fi
    if (( bytes >= archive_bytes )) && ! verify by_class.zip.part; then
        truncate -s 0 by_class.zip.part
        bytes=0
    fi
    if (( bytes < archive_bytes )); then
        curl -fLSs --retry 3 --continue-at - --output by_class.zip.part "$url"
    fi
    verify by_class.zip.part || { echo 'NIST archive checksum mismatch' >&2; exit 1; }
    mv -- by_class.zip.part by_class.zip
else
    verify by_class.zip || { echo 'NIST archive checksum mismatch' >&2; exit 1; }
fi
tmp=$(mktemp -d .extract.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
if ! ready by_class; then
    [[ ! -e by_class ]] || { echo 'Expected a new image directory' >&2; exit 1; }
    unzip -q by_class.zip 'by_class/3[0-9]/hsf_[0123467]/hsf_*.png' -d "$tmp"
    echo "$sha" > "$tmp/by_class/.complete"
    mv -- "$tmp/by_class" by_class
fi
if ! ready writer-index; then
    [[ ! -e writer-index ]] || { echo 'Expected a new writer index directory' >&2; exit 1; }
    unzip -q by_class.zip 'by_class/3[0-9]/hsf_[0123467].mit' -d "$tmp"
    echo "$sha" > "$tmp/by_class/.complete"
    mv -- "$tmp/by_class" writer-index
fi
echo "Digits ready in $PWD/by_class"
