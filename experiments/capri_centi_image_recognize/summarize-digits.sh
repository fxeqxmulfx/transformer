#!/usr/bin/env bash
# Summarize digit runs: ./summarize-digits.sh [runs/DIR...]
# One row per run: weights, epochs, final and best validation accuracy, training seconds,
# HSF 4 accuracy when ./train-digits.sh --test has been run.
cd "$(dirname "$0")"
printf "%-44s %8s %6s %9s %9s %8s %9s\n" run weights epochs final best seconds hsf_4
for dir in "${@:-runs/size}"; do
    for log in $(find "$dir" -name train.log | sort); do
        run=${log%/train.log}
        awk -v run="${run#runs/}" -v test="$run/test.log" '
            /parameters=/ { for (i = 1; i <= NF; ++i) if ($i ~ /^parameters=/) { split($i, a, "="); w = a[2] } }
            /split=hsf_4/ { for (i = 1; i <= NF; ++i) if ($i ~ /^accuracy=/) { split($i, a, "="); hsf = a[2] } }
            /split=validation/ { for (i = 1; i <= NF; ++i) if ($i ~ /^accuracy=/) { split($i, a, "="); last = a[2]; if (a[2] > best) best = a[2] }; ++epochs }
            /seconds=/ && /step=/ { for (i = 1; i <= NF; ++i) if ($i ~ /^seconds=/) { split($i, a, "="); secs = a[2] } }
            END {
                t = hsf == "" ? "-" : hsf
                while ((getline line < test) > 0) if (line ~ /accuracy=/) { n = split(line, f, " "); for (i = 1; i <= n; ++i) if (f[i] ~ /^accuracy=/) { split(f[i], a, "="); t = a[2] } }
                printf "%-44s %8s %6d %9s %9s %8.0f %9s\n", run, w, epochs, last == "" ? "-" : last, best == "" ? "-" : best, secs, t
            }' "$log"
    done
done
