#!/usr/bin/env bash
# What the untouched networks hold at the places, and what a clock alone would answer after changes at c. The
# predictions of the README were made from this. Arguments as for accuracies.sh. About 10 minutes.
set -euo pipefail
cd "$(dirname "$0")"
mixed=${1:-../capri_milli_mixed/runs}/transition
third=${2:-../capri_milli_v3/runs}
mkdir -p runs
measure() { nice -n 15 target/release/capri-milli-remove-waves-check "$@"; }
measure drawn --seed 0 "$third"/division-hidden-long/seed0-1000.f32 | tee runs/drawn.txt
measure untouched --program v2 --seed 4 --hide-pairs 500 "$mixed"/s4/weights-441047.f32 > runs/untouched-s4.txt
measure untouched --program v2 --seed 3 --hide-pairs 500 "$mixed"/s3/weights-441047.f32 > runs/untouched-s3.txt
measure untouched --program v3 --seed 0 --hide-pairs 500 "$third"/division-hidden-long/seed0.f32 > runs/untouched-v3.txt
measure untouched --program v3 --seed 0 "$third"/division-path/seed0-100000.f32 > runs/untouched-path0.txt
measure untouched --program v3 --seed 1 "$third"/division-path/seed1-100000.f32 > runs/untouched-path1.txt
