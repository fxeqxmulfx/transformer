#!/usr/bin/env bash
# Every change of the README on the final weights of five runs and on two sets of weights before training, a file of
# runs/ for each network and place. Arguments as for accuracies.sh; a third one, a pattern, picks files by name.
# About an hour and a half when a third of 3 threads is free.
set -euo pipefail
cd "$(dirname "$0")"
mixed=${1:-../capri_milli_mixed/runs}/transition
third=${2:-../capri_milli_v3/runs}
wanted=${3:-.}
mkdir -p runs
# change NAME PLACE OPTIONS... WEIGHTS
change() {
  local name=$1 place=$2
  shift 2
  [[ $name-$place =~ $wanted ]] || return 0
  nice -n 15 target/release/capri-milli-remove-waves-check change --place "$place" "$@" > "runs/change-$name-$place.partial"
  mv "runs/change-$name-$place.partial" "runs/change-$name-$place.txt"
}
for place in c4 b2 b3 c3; do
  change s4 $place --program v2 --seed 4 --hide-pairs 500 "$mixed"/s4/weights-441047.f32
  change s3 $place --program v2 --seed 3 --hide-pairs 500 "$mixed"/s3/weights-441047.f32
  change v3 $place --program v3 --seed 0 --hide-pairs 500 "$third"/division-hidden-long/seed0.f32
  change path0 $place --program v3 --seed 0 "$third"/division-path/seed0-100000.f32
  change path1 $place --program v3 --seed 1 "$third"/division-path/seed1-100000.f32
done
for place in c4 b2; do
  change initial-s4 $place --only main --program v2 --seed 4 --hide-pairs 500 "$mixed"/s4/weights-0.f32
  change initial-v3 $place --only main --program v3 --seed 0 --hide-pairs 500 initial-0
done
