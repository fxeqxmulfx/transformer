#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${SWEEP_DIR:-"$experiment/runs/w32-rms-seed11-cap3000-wd0.0001"}

build() {
    cargo build --release --locked --manifest-path "$experiment/Cargo.toml" --target-dir "$experiment/target"
}

case "${1:-depth}" in
    depth)
        layers=${2:-16}
        cap=${3:-20000}
        if (( $# > 3 )) || [[ ! $layers =~ ^[1-9][0-9]*$ || ! $cap =~ ^[1-9][0-9]*$ ]]; then
            echo "Usage: $0 depth [LAYERS [MAX_UPDATES]]" >&2
            exit 2
        fi
        build
        parent=${SWEEP_DIR:-"$experiment/runs"}
        mkdir -p -- "$parent"
        trial=$(mktemp -d -- "$parent/w32-depth$layers-cap$cap.XXXXXXXX")
        echo "Timing run: $trial"
        echo "seed,step_99,seconds_99,step_100,seconds_100,last_step,heldout_correct,heldout_total,elapsed_seconds" > "$trial/summary.csv"
        for seed in 11 17 23; do
            directory="$trial/seed-$seed"
            mkdir -- "$directory"
            "$experiment/target/release/rotate90-silu" stack "$layers" "$seed" "$cap" "$directory/curve.csv" | tee "$directory/run.log"
            awk -F, -v seed="$seed" '
                BEGIN { OFS = "," }
                NR > 1 && !hit99 && 100 * $2 >= 99 * $3 { hit99 = 1; s99 = $1; t99 = $5 }
                NR > 1 && !hit100 && $2 == $3 { hit100 = 1; s100 = $1; t100 = $5 }
                END { print seed, s99, t99, s100, t100, $1, $2, $3, $5 }
            ' "$directory/curve.csv" >> "$trial/summary.csv"
        done
        cat -- "$trial/summary.csv"
        ;;
    run|reset)
        build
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
        echo "Usage: $0 [run|status|watch|reset|depth [LAYERS [MAX_UPDATES]]]"
        echo "By default, depth times a plain W32 residual stack (16 layers, up to 20000 updates for each of seeds 11, 17 and 23)."
        echo "run starts or resumes the 512-case sweep. status and watch read its live report."
        echo "reset deletes completed and partial cases and clears the report when the writer is idle."
        echo "depth creates a fresh directory under ${SWEEP_DIR:-"$experiment/runs"}. The mask sweep uses $out."
        ;;
    *) echo "Unknown command: $1. Use run, status, watch, reset, or depth." >&2; exit 2 ;;
esac
