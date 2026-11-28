#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${SWEEP_DIR:-"$experiment/runs/w32-rms-seed11-cap3000"}

case "${1:-run}" in
    run)
        cargo build --release --locked --manifest-path "$experiment/Cargo.toml" --target-dir "$experiment/target"
        exec "$experiment/target/release/rotate90-silu" sweep 11 3000 "$out"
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
        echo "Usage: $0 [run|status|watch]"
        echo "run starts or resumes the 512-case sweep. status and watch read its live report."
        echo "Output directory: $out (override with SWEEP_DIR)"
        ;;
    *) echo "Unknown command: $1. Use run, status, or watch." >&2; exit 2 ;;
esac
