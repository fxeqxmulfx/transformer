#!/usr/bin/env bash
# holds.sh PROGRAM ARM...: the arms `few`, `many` or `none` of the waves held changed up to the switch, 4 seeds each, side by side. From
# experiments/capri_milli_mixed. A run stops 8,000 updates after the control's 10% of the hidden pairs at the latest.
set -euo pipefail
program=$1; shift
base=runs/why/clock-waves/runs
for arm in "$@"; do
  change=$arm; [[ $arm == none ]] || change=$arm:1.5
  for line in "100 50000 70500" "106 80000 97500" "107 120000 143750" "108 60000 81250"; do
    read -r seed update cap <<< "$line"
    out=$base/held-$arm-s$seed
    mkdir -p "$out"
    command="why clock-waves hold $change 1.07 $seed runs/why/cohort/s$seed:$update $cap 2500 $out"
    echo "$program $command" > "$out/command.txt"
    git rev-parse HEAD > "$out/commit.txt"
    "$program" $command > "$out/train.log" &
  done
  wait
done
