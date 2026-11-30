#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${SWEEP_DIR:-"$experiment/runs/w32-rms-seed11-cap3000-wd0.0001"}

build() {
    cargo build --release --locked --manifest-path "$experiment/Cargo.toml" --target-dir "$experiment/target"
}

show_report() {
    if [[ -f "$1/report.md" ]]; then
        cat -- "$1/report.md"
    else
        echo "Waiting for the first report in $1"
    fi
}

case "${1:-depth}" in
    capri-adamw|capri-nhop)
        build
        exec "$experiment/target/release/rotate90-analytic" "$@"
        ;;
    capri-wsd)
        layers=${2:-16}
        seed=${3:-11}
        cap=${4:-3000}
        opts=("${@:5}")
        width=${7-32}
        if (( ${#opts[@]} == 1 || ${#opts[@]} > 3 )) ||
            [[ ! $layers =~ ^[1-9][0-9]*$ || ! $seed =~ ^[0-9]+$ || ! $cap =~ ^[1-9][0-9]*$ ]]; then
            echo "Usage: $0 capri-wsd [LAYERS [SEED [MAX_UPDATES [PEAK_LR WEIGHT_DECAY [WIDTH]]]]]" >&2
            exit 2
        fi
        if [[ ! $width =~ ^([2-9]|[12][0-9]|3[0-2])$ ]] || (( width % 2 )); then
            echo "Expected an even width in 2..32." >&2
            exit 2
        fi
        optimizer_suffix=
        if (( ${#opts[@]} )); then
            number='^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$'
            if [[ ! ${opts[0]} =~ $number || ! ${opts[1]} =~ $number ]]; then
                echo "Expected numeric PEAK_LR and WEIGHT_DECAY." >&2
                exit 2
            fi
            optimizer_suffix="-lr${opts[0]}-wd${opts[1]}"
        fi
        model_out=${SWEEP_DIR:-"$experiment/runs/capri-wsd-w$width-depth$layers-seed$seed-cap$cap-mask92$optimizer_suffix"}
        build
        echo "capri-wsd W$width, mask 92: $model_out"
        exec "$experiment/target/release/rotate90-analytic" capri-wsd "$layers" "$seed" "$cap" "$model_out" "${opts[@]}"
        ;;
    capri-mini|rotate90|rotate90-argand)
        command=$1
        layers=${2:-16}
        seed=${3:-11}
        cap=${4:-20000}
        default_mask=92
        if [[ $command == rotate90-argand ]]; then
            default_mask=28
        fi
        mask=$default_mask
        ffn_width=32
        if [[ $command == capri-mini ]]; then
            ffn_width=${5-32}
            if [[ ! $ffn_width =~ ^(32|64|128|256)$ ]]; then
                echo "Expected capri-mini FFN width 32, 64, 128 or 256." >&2
                exit 2
            fi
        else
            mask=${5-$default_mask}
        fi
        if (( $# > 5 )) ||
            [[ ! $layers =~ ^[1-9][0-9]*$ || ! $seed =~ ^[0-9]+$ || ! $cap =~ ^[1-9][0-9]*$ ]]; then
            echo "See $0 --help for $command arguments." >&2
            exit 2
        fi
        if [[ $mask != 28 && $mask != 92 ]]; then
            echo "Expected Rotate90 mask 28 or 92." >&2
            exit 2
        fi
        mask_suffix=
        if [[ $mask == 92 ]]; then
            mask_suffix=-mask92
        fi
        ffn_suffix=
        if [[ $ffn_width != 32 ]]; then
            ffn_suffix="-ffn$ffn_width"
        fi
        model_out=${SWEEP_DIR:-"$experiment/runs/${command}-w32-depth$layers-seed$seed-cap$cap$mask_suffix$ffn_suffix"}
        build
        if [[ $command != rotate90-argand ]]; then
            model_args=("$command" "$layers" "$seed" "$cap" "$model_out")
            if [[ $command == capri-mini ]]; then
                echo "$command W32, FFN width $ffn_width, mask $mask: $model_out"
                model_args+=("$ffn_width")
            else
                echo "$command W32, mask $mask: $model_out"
                model_args+=("$mask")
            fi
            exec "$experiment/target/release/rotate90-analytic" "${model_args[@]}"
        fi
        mkdir -p -- "$model_out"
        echo "Rotate90 W32 with Argand FFN, mask $mask: $model_out"
        exec "$experiment/target/release/rotate90-analytic" rotate90-argand "$layers" "$seed" "$cap" "$model_out/curve.csv" "$mask"
        ;;
    capri-activations)
        seed=${2:-11}
        cap=${3:-1000}
        if [[ ! $seed =~ ^[0-9]+$ || ! $cap =~ ^[1-9][0-9]*$ ]]; then
            echo "Usage: $0 capri-activations [SEED [MAX_UPDATES [ACTIVATION ...]]]" >&2
            exit 2
        fi
        build
        runner="$experiment/target/release/rotate90-analytic"
        if (( $# > 3 )); then
            choices=("${@:4}")
        else
            listed=$("$runner" capri-activation-list)
            mapfile -t choices <<< "$listed"
        fi
        parent=${SWEEP_DIR:-"$experiment/runs"}
        mkdir -p -- "$parent"
        trial=$(mktemp -d -- "$parent/capri-activations-depth256-seed$seed-cap$cap.XXXXXXXX")
        echo "Activation sweep: $trial"
        echo "activation,parameters_per_block,score_every,first100,seconds100,first99,best_correct,best_step,last_step,status" > "$trial/summary.csv"
        for name in "${choices[@]}"; do
            if [[ ! $name =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]]; then
                echo "Invalid activation name: $name" >&2
                exit 2
            fi
            echo "Training $name"
            "$runner" capri-activation "$name" "$seed" "$cap" "$trial/$name" | tee "$trial/$name.log"
            case_dir="$trial/$name/case-092"
            width=1024
            interval=1
            if [[ ! -d $case_dir ]]; then
                case_dir="$trial/$name"
                width=1056
                interval=10
            fi
            nonfinite=
            if [[ -f $case_dir/nonfinite.txt ]]; then
                read -r nonfinite < "$case_dir/nonfinite.txt"
            fi
            awk -F, -v name="$name" -v weights="$width" -v every="$interval" -v stop="$nonfinite" '
                BEGIN { OFS = ","; status = "cap"; best = -1 }
                NR > 1 {
                    last = $1
                    if (tolower($4) ~ /nan|inf/) { stop = $1; next }
                    if ($2 > best) { best = $2; peak = $1 }
                    if (first99 == "" && 100 * $2 >= 99 * $3) first99 = $1
                    if (first100 == "" && $2 == $3) { first100 = $1; seconds = $5; status = "perfect" }
                }
                END {
                    if (stop != "") { last = stop; status = "nonfinite" }
                    print name, weights, every, first100, seconds, first99, best, peak, last, status
                }
            ' "$case_dir/curve.csv" | tee -a "$trial/summary.csv"
        done
        ;;
    capri-inits)
        cap=${2:-2000}
        depth=${CAPRI_INIT_DEPTH:-256}
        if [[ ! $cap =~ ^[1-9][0-9]*$ || ! $depth =~ ^[1-9][0-9]*$ ]]; then
            echo "Usage: $0 capri-inits [MAX_UPDATES [INITIALIZATION ...]]" >&2
            exit 2
        fi
        build
        runner="$experiment/target/release/rotate90-analytic"
        if (( $# > 2 )); then
            choices=("${@:3}")
        else
            listed=$("$runner" capri-init-list)
            mapfile -t choices <<< "$listed"
        fi
        parent=${SWEEP_DIR:-"$experiment/runs"}
        mkdir -p -- "$parent"
        trial=$(mktemp -d -- "$parent/capri-inits-depth$depth-cap$cap.XXXXXXXX")
        echo "Initialization sweep: $trial"
        echo "initialization,seed,first100,first99,best_correct,best_step,last_step,nonfinite_at" > "$trial/summary.csv"
        for name in "${choices[@]}"; do
            if [[ ! $name =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]]; then
                echo "Invalid initialization name: $name" >&2
                exit 2
            fi
            mkdir -- "$trial/$name"
            for seed in 11 17 23; do
                echo "Training $name, seed $seed"
                site="$trial/$name/seed-$seed"
                "$runner" capri-init "$name" "$seed" "$cap" "$site" "$depth" | tee "$trial/$name/seed-$seed.log"
                awk -F, -v name="$name" -v seed="$seed" '
                    BEGIN { OFS = "," }
                    NR == 2 && $1 == 92 { print name, seed, $16, $15, $14, $13, $11, $17; found = 1 }
                    END { if (!found) exit 1 }
                ' "$site/summary.csv" | tee -a "$trial/summary.csv"
            done
        done
        ;;
    depth|depth-status|depth-watch|timing)
        command=${1:-depth}
        layers=${2:-16}
        cap=${3:-20000}
        if (( $# > 3 )) || [[ ! $layers =~ ^[1-9][0-9]*$ || ! $cap =~ ^[1-9][0-9]*$ ]]; then
            echo "Usage: $0 $command [LAYERS [MAX_UPDATES]]" >&2
            exit 2
        fi
        stack_out=${SWEEP_DIR:-"$experiment/runs/w32-depth$layers-rms-bf16-seed11-cap$cap"}
        case "$command" in
            depth)
                build
                echo "Depth sweep: $stack_out"
                exec "$experiment/target/release/rotate90-analytic" sweep-depth "$layers" 11 "$cap" "$stack_out"
                ;;
            depth-status)
                show_report "$stack_out"
                exit
                ;;
            depth-watch)
                exec watch --interval 2 --no-title --exec "$experiment/sweep.sh" depth-status "$layers" "$cap"
                ;;
        esac
        build
        parent=${SWEEP_DIR:-"$experiment/runs"}
        mkdir -p -- "$parent"
        trial=$(mktemp -d -- "$parent/w32-depth$layers-cap$cap.XXXXXXXX")
        echo "Timing run: $trial"
        echo "seed,step_99,seconds_99,step_100,seconds_100,last_step,heldout_correct,heldout_total,elapsed_seconds" > "$trial/summary.csv"
        for seed in 11 17 23; do
            directory="$trial/seed-$seed"
            mkdir -- "$directory"
            "$experiment/target/release/rotate90-analytic" stack "$layers" "$seed" "$cap" "$directory/curve.csv" | tee "$directory/run.log"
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
        exec "$experiment/target/release/rotate90-analytic" "$command" 11 3000 "$out"
        ;;
    status)
        show_report "$out"
        ;;
    watch)
        export SWEEP_DIR="$out"
        exec watch --interval 2 --no-title --exec "$experiment/sweep.sh" status
        ;;
    -h|--help)
        echo "Usage: $0 [run|status|watch|reset|{depth|depth-status|depth-watch|timing} [LAYERS [MAX_UPDATES]]|capri-mini [LAYERS [SEED [MAX_UPDATES [FFN_WIDTH]]]]|{rotate90|rotate90-argand} [LAYERS [SEED [MAX_UPDATES [MASK]]]]]"
        echo "capri-mini starts or resumes W32 ReLU with mask 92 (defaults: 16 layers, seed 11, 20000 updates, FFN width 32; also accepts 64, 128 or 256)."
        echo "capri-wsd [LAYERS [SEED [MAX_UPDATES [PEAK_LR WEIGHT_DECAY [WIDTH]]]]] uses AdamW (beta1 0.9, beta2 0.95) and WSD (2% warmup, 20% cosine decay to zero). Defaults: 16 layers, seed 11, 3000 updates, peak LR 0.1, decay 0.0001, width 32."
        echo "capri-adamw WIDTH DEPTH SEED CAP DIRECTORY SCHEDULE BETA1 BETA2 EPSILON PEAK_LR WEIGHT_DECAY [EMBEDDING_DECAY] [--training-seed SEED] [--train-rows ROWS] tests a custom AdamW plan."
        echo "capri-nhop SEED UPDATES NEW_DIRECTORY [LAYERS [SCALE_DEPTH [mini|capri]]] trains W32 point-read N-Hop. Defaults: 3 layers, stored, mini. Scale depth: stored, executed or executed-writes."
        echo "rotate90 runs the historical W32 benchmark with embedding variance 1/32 and mask 28 or 92 (default 92)."
        echo "rotate90-argand trains the complex-product FFN variant in a fresh directory with the same argument defaults and mask 28 or 92 (default 28)."
        echo "capri-activations [SEED [MAX_UPDATES [ACTIVATION ...]]] compares the capri-mini activations at depth 256."
        echo "capri-inits [MAX_UPDATES [INITIALIZATION ...]] compares initializations on seeds 11, 17 and 23. CAPRI_INIT_DEPTH defaults to 256."
        echo "depth (default) starts or resumes a 512-mask sweep at the selected depth (default 16), with seed 11 and up to 20000 updates per mask."
        echo "depth-status and depth-watch read the report for that depth and budget."
        echo "timing measures the fixed pre-norm stack in a fresh directory for seeds 11, 17 and 23."
        echo "run starts or resumes the one-layer mask sweep. status and watch read its report."
        echo "reset clears the one-layer sweep when its writer is idle."
        ;;
    *) echo "Unknown command: $1. See $0 --help." >&2; exit 2 ;;
esac
