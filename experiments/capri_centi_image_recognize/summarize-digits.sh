#!/usr/bin/env bash
# Summarize digit runs: ./summarize-digits.sh [runs/DIR...]
# One row per run: weights, weights the digit task reads, epochs evaluated, final and best
# validation accuracy, training seconds, last HSF 4 accuracy (from --test-each-epoch or
# ./train-digits.sh --test).
# The task reads 18 of the 279 table rows: pixel values 0 and 255 (SD19 PNGs are 1-bit;
# 128 / 8 leaves no PAD), SUMMARY, PAST, SRC, /SRC, TEXT, NEXT and the ten digits.
cd "$(dirname "$0")"
printf "%-36s %8s %8s %6s %9s %9s %8s %9s\n" run weights used evals final best seconds hsf_4
for dir in "${@:-runs/size}"; do
    for log in $(find "$dir" -name train.log | sort); do
        run=${log%/train.log}
        width=$(awk '{for (i=1; i<=NF; ++i) {if (prev=="--width") print $i; prev=$i}}' "$run/args")
        awk -v run="${run#runs/}" -v test="$run/test.log" -v width="${width:-0}" '
            /parameters=/ { for (i = 1; i <= NF; ++i) if ($i ~ /^parameters=/) { split($i, a, "="); w = a[2] } }
            /split=hsf_4/ { for (i = 1; i <= NF; ++i) if ($i ~ /^accuracy=/) { split($i, a, "="); hsf = a[2] } }
            /split=validation/ { for (i = 1; i <= NF; ++i) if ($i ~ /^accuracy=/) { split($i, a, "="); last = a[2]; if (a[2] > best) best = a[2] }; ++epochs }
            /seconds=/ && /step=/ { for (i = 1; i <= NF; ++i) if ($i ~ /^seconds=/) { split($i, a, "="); secs = a[2] } }
            END {
                t = hsf == "" ? "-" : hsf
                while ((getline line < test) > 0) if (line ~ /accuracy=/) { n = split(line, f, " "); for (i = 1; i <= n; ++i) if (f[i] ~ /^accuracy=/) { split(f[i], a, "="); t = a[2] } }
                printf "%-36s %8s %8s %6d %9s %9s %8.0f %9s\n", run, w, w == "" ? "" : w - 261 * width, epochs, last == "" ? "-" : last, best == "" ? "-" : best, secs, t
            }' "$log"
    done
done
