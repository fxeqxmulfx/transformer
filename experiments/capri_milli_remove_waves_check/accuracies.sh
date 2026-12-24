#!/usr/bin/env bash
# The untouched networks: accuracies over all 903,264 triples, to compare with the logs of the runs and with the README
# of capri_milli_bases. Arguments: the folders of runs of capri_milli_mixed and capri_milli_v3. About 5 minutes.
set -euo pipefail
cd "$(dirname "$0")"
mixed=${1:-../capri_milli_mixed/runs}/transition
third=${2:-../capri_milli_v3/runs}
mkdir -p runs
measure() { nice -n 15 target/release/capri-milli-remove-waves-check accuracies "$@"; }
{
  measure --program v2 --seed 4 --hide-pairs 500 "$mixed"/s4/weights-{0,123000,441047}.f32
  measure --program v2 --seed 3 --hide-pairs 500 "$mixed"/s3/weights-{0,396000,441047}.f32
  measure --program v3 --seed 0 --hide-pairs 500 initial-0 "$third"/division-hidden-long/seed0-40000.f32 "$third"/division-hidden-long/seed0.f32
  measure --program v3 --seed 0 "$third"/division-path/seed0-{30000,100000}.f32
  measure --program v3 --seed 1 "$third"/division-path/seed1-{30000,100000}.f32
} | tee runs/accuracies.txt
