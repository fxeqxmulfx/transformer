#!/usr/bin/env bash
# Not planned before the runs: the characters of x changed at every read of b by c at once, b itself left as it is,
# and changed before the last block at b and at c together. Arguments as for accuracies.sh. About 15 minutes.
set -euo pipefail
cd "$(dirname "$0")"
mixed=${1:-../capri_milli_mixed/runs}/transition
third=${2:-../capri_milli_v3/runs}
mkdir -p runs
reads() { nice -n 15 target/release/capri-milli-remove-waves-check reads "$@"; }
reads --program v2 --seed 4 --hide-pairs 500 "$mixed"/s4/weights-441047.f32 > runs/reads-s4.txt
reads --program v2 --seed 3 --hide-pairs 500 "$mixed"/s3/weights-441047.f32 > runs/reads-s3.txt
reads --program v3 --seed 0 --hide-pairs 500 "$third"/division-hidden-long/seed0.f32 > runs/reads-v3.txt
reads --program v3 --seed 0 "$third"/division-path/seed0-100000.f32 > runs/reads-path0.txt
reads --program v3 --seed 1 "$third"/division-path/seed1-100000.f32 > runs/reads-path1.txt
# How many components hold 90 % and 99 % at each place.
for place in b1 b2 b3 c3 c4; do
  describe() { nice -n 15 target/release/capri-milli-remove-waves-check change --place $place --only description "$@"; }
  describe --program v2 --seed 4 --hide-pairs 500 "$mixed"/s4/weights-441047.f32
  describe --program v2 --seed 3 --hide-pairs 500 "$mixed"/s3/weights-441047.f32
  describe --program v3 --seed 0 --hide-pairs 500 "$third"/division-hidden-long/seed0.f32
  describe --program v3 --seed 0 "$third"/division-path/seed0-100000.f32
  describe --program v3 --seed 1 "$third"/division-path/seed1-100000.f32
done > runs/descriptions.txt
