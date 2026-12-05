#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
reuse=()
if [[ $# -ge 2 && ${@: -2:1} == --reuse ]]; then
    reuse=(--reuse "${@: -1}")
    set -- "${@:1:$#-2}"
fi
if [[ $# -lt 1 || $# -gt 4 || $1 != runs/* || ! ${2:-1000} =~ ^[1-9][0-9]*$
    || ! ${4:-4} =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: %s runs/NEW_DIRECTORY [UPDATES [PEAK_RATE [WORKERS]]] [--reuse LEGACY_DIRECTORY]\n' "$0" >&2
    exit 2
fi
out=$1
budget=${2:-1000}
rate=${3:-0.01}
workers=${4:-1}
cargo build --release --locked --offline
mkdir -p runs
mkdir -- "$out"
sha256sum target/release/capri > "$out/binary.sha256"
# One process trains a batch of cases of one depth at once on each of WORKERS CUDA
# streams, and writes each case's curve, summary and log as one process per case
# did. The FFNs use ReLU, and the grid also takes every core of the CPU, or CORES
# cores; ACTIVATION=silu puts SiLU in their place, which only the GPU runs.
cores=()
if [[ -n ${CORES:-} ]]; then
    cores=(--cores "$CORES")
fi
if [[ -n ${ACTIVATION:-} ]]; then
    cores+=(--activation "$ACTIVATION")
fi
target/release/capri milli-division-grid "$out" "$budget" "$rate" "$workers" "${cores[@]}" "${reuse[@]}"
