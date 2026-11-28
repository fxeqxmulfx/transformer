#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${SWEEP_DIR:-"$experiment/runs/w32-rms-seed11-cap3000-wd0.0001"}

case "${1:-run}" in
    run|reset)
        cargo build --release --locked --manifest-path "$experiment/Cargo.toml" --target-dir "$experiment/target"
        command=sweep
        if [[ ${1:-run} == reset ]]; then command=sweep-reset; fi
        exec "$experiment/target/release/rotate90-silu" "$command" 11 3000 "$out"
        ;;
    status)
        if [[ -f "$out/report.md" ]]; then
            cat -- "$out/report.md"
        else
            echo "Waiting for the first report in $out"
        fi
        ;;
    watch)
        export SWEEP_DIR="$out"
        exec watch --interval 2 --no-title --exec "$experiment/sweep.sh" status
        ;;
    -h|--help)
        echo "Usage: $0 [run|status|watch|reset]"
        echo "run starts or resumes the 512-case sweep. status and watch read its live report."
        echo "reset deletes completed and partial cases and clears the report when the writer is idle."
        echo "Output directory: $out (override with SWEEP_DIR)"
        ;;
    *) echo "Unknown command: $1. Use run, status, watch, or reset." >&2; exit 2 ;;
esac
