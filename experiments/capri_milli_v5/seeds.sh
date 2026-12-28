#!/usr/bin/env bash
# Trains Capri-Milli v5 on the seeds given, one after another, by the recipe of the 32 v2 seeds of
# ../capri_milli_mixed/runs/why/cohort: the same first weights, halves, hidden pairs and batches.
set -euo pipefail
cd "$(dirname "$0")"
for seed in "$@"; do
    mkdir -p "runs/cohort/s$seed"
    target/release/capri-milli-v5 train --seed "$seed" --stop-at 160000 --save "runs/cohort/s$seed" --save-every 10000 \
        >"runs/cohort/s$seed/train.log"
done
