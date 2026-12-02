#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
if [[ $# != 1 || $1 != runs/* ]]; then
    printf 'Usage: %s runs/NEW_DIRECTORY\n' "$0" >&2
    exit 2
fi
out=$1
mkdir -p runs
mkdir -- "$out"
cargo +stable build --release --locked --offline

run() {
    local label=$1
    shift
    printf '%s\n' "$label"
    target/release/capri "$@" > "$out/$label.log" 2>&1
}

for seed in 11 17 23; do
    for arm in full no-qk-norm softmax rope; do
        name="$arm-s$seed"
        run "$name" milli-retrieval "$seed" 4000 8 "$out/$name" "$arm" 3
    done
    name="relay-s$seed"
    run "$name" milli-relay "$seed" 2000 "$out/$name"
    name="probe-s$seed"
    run "$name" milli-probes "$seed" "$out/$name"
done

for lag in 1 6; do
    for seed in 11 17 23; do
        name="position-l$lag-s$seed"
        run "$name" milli-position "$seed" 3000 "$out/$name" "$lag"
    done
done
