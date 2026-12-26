#!/usr/bin/env bash
# run.sh PROGRAM NAME SEED UPDATE STOP SAVES [OPTION...]: trains runs/why/clock-waves/starts/NAME from UPDATE to STOP. From
# experiments/capri_milli_mixed; the arguments after PROGRAM are a line of runs.txt.
set -euo pipefail
program=$1 name=$2 seed=$3 update=$4 stop=$5 saves=$6; shift 6
base=runs/why/clock-waves
out=$base/runs/$name
mkdir -p "$out"
command="recipe --trainer fused --layers 4 --batch 2048 --epochs 2000 --stop-at $stop --rate 1e-2 --decay 1e-2 --seed $seed --hide-pairs 500 --from $base/starts/$name:$update --save $out --save-at $saves $*"
echo "$program $command" > "$out/command.txt"
git rev-parse HEAD > "$out/commit.txt"
exec "$program" $command > "$out/train.log"
