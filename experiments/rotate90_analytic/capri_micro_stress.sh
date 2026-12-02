#!/usr/bin/env bash
# Train capri-micro, W128 × D16 with FFN width 512, on stress tasks with the default AdamW:
# learning rate LR and weight decay WD on every weight, betas 0.9 and 0.98, epsilon 1e-8,
# 1,000 epochs on seeds 11, 17 and 23. The rate rises linearly over the first 1% of the
# task's updates and falls by a cosine to zero over the last 10%. An epoch is one pass over
# the task's training half in batches of 512, so its updates follow the size of that half.
# Each task gets OUT/TASK.csv; a rerun skips the rows it has. OUT/STOP ends the run between
# tasks.
#
#   capri_micro_stress.sh BINARY DATA OUT LR WD TASK...
#
# DATA holds the TASK.rows files of `convex-stress-arithmetic-data export`.
set -euo pipefail
if (($# < 6)); then
    echo "usage: $0 BINARY DATA OUT LR WD TASK..." >&2
    exit 2
fi
binary=$1 data=$2 out=$3 lr=$4 wd=$5
shift 5
mkdir -p "$out"
for task in "$@"; do
    [[ -e $out/STOP ]] && break
    rows=$(grep -c '^train ' "$data/$task.rows")
    updates=$(((rows + 511) / 512 * 1000))
    trial="wsd:$((updates / 100)):$((updates / 10)),1000,$lr,$wd,$wd,0.9,0.98,1e-8"
    echo "== $task: $rows training rows, $updates updates, $trial"
    "$binary" capri-micro 128 16 512 "$out/$task.csv" 11,17,23 --task="$data/$task.rows" "$trial"
done
