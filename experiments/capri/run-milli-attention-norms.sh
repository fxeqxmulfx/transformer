#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
if [[ $# -lt 1 || $# -gt 3 || $1 != runs/* || ! ${2:-1000} =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: %s runs/NEW_DIRECTORY [UPDATES [PEAK_RATE]]\n' "$0" >&2
    exit 2
fi
out=$1
budget=${2:-1000}
rate=${3:-0.01}
cargo build --release --locked --offline
mkdir -p runs
mkdir -- "$out"
sha256sum target/release/capri > "$out/binary.sha256"

failures=0
for depth in 32 64 128; do
    for seed in 11 17 23; do
        for mask in 0 1 2 3 4 5 6 7; do
            name="d$depth-s$seed-m$mask"
            printf '%s\n' "$name"
            if ! target/release/capri milli-division-norms "$mask" "$depth" "$seed" "$budget" "$rate" "$out/$name" > "$out/$name.log" 2>&1; then
                failures=$((failures + 1))
                printf 'Failed: %s\n' "$out/$name.log" >&2
            fi
        done
    done
done
if (( failures )); then
    printf '%d runs failed\n' "$failures" >&2
    exit 1
fi
