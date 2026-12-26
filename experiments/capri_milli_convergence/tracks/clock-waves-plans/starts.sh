#!/usr/bin/env bash
# starts.sh PROGRAM first|goes-on: writes the changed starts to runs/why/clock-waves/starts. From experiments/capri_milli_mixed; the starts that
# go on from runs of runs.txt need those runs first.
set -euo pipefail
program=$1
base=runs/why/clock-waves
starts=$base/starts
cohort=runs/why/cohort
plant() { "$program" why clock-waves plant "$@"; }
if [[ $2 == goes-on ]]; then
  for seed in 102 104 107; do plant $base/runs/start-strong-s$seed:30000 $starts/strong-on-s$seed none; done
  for seed in 102 103 104 107 109 110; do plant $base/runs/start-shuffled-s$seed:30000 $starts/shuffled-on-s$seed none; done
  exit
fi
for seed in 102 103 104 107 109 110; do
  plant $cohort/s$seed:0 $starts/start-s$seed "draw:8*2,8*0:$seed"
  plant $cohort/s$seed:0 $starts/start-strong-s$seed "draw:4*5:$((seed + 1000))"
  plant $starts/start-strong-s$seed:0 $starts/start-shuffled-s$seed shuffled:$seed
  plant $cohort/s$seed:0 $starts/start-twelve-s$seed "draw:12*2.61:$((seed + 3000))"
  plant $cohort/s$seed:10000 $starts/later-s$seed "draw:8*2,8*0:$((seed + 2000))"
done
for from in 100:50000 106:80000 107:120000 108:60000; do
  seed=${from%:*}
  plant $cohort/s$from $starts/few-s$seed few:1.5
  plant $cohort/s$from $starts/company-s$seed company:2
  plant $cohort/s$from $starts/alone-s$seed alone:2
done
