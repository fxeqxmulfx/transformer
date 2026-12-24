#!/usr/bin/env bash
# Measures saved weights of the division runs of capri_milli_v3 and capri_milli_mixed, whose folders of runs are the
# arguments, into runs/. 40 minutes on 6 threads of a busy machine.
set -euo pipefail
cd "$(dirname "$0")"
third=${1:-../capri_milli_v3/runs}
mixed=${2:-../capri_milli_mixed/runs}/transition
mkdir -p runs
measure() { nice -n 15 target/release/capri-milli-bases "$@"; }
# files PREFIX UPDATE... : the weights that a run kept
files() { local prefix=$1; shift; printf "$prefix-%s.f32\n" "$@"; }

measure --program capri_milli_mixed --seed 4 --hide-pairs 500 --log "$mixed/s4.log" $(files "$mixed/s4/weights" \
  0 20000 50000 100000 120000 123000 124000 125000 127250 150000 396000 441047) > runs/mixed-seed4.txt
measure --program capri_milli_mixed --seed 3 --hide-pairs 500 --log "$mixed/s3.log" $(files "$mixed/s3/weights" \
  0 50000 200000 290000 300000 303000 304000 305000 307000 330000 396000 441047) > runs/mixed-seed3.txt
# capri_milli_v3 did not keep its initial weights; a draw from their distribution stands for them.
measure --program capri_milli_v3 --seed 0 --hide-pairs 500 --log "$third/division-hidden-long/seed0.log" initial-0 \
  $(files "$third/division-hidden-long/seed0" 20000 40000 100000 160000 172000 181000 189000 207000 300000 396000 441000) \
  > runs/third-hidden-seed0.txt
# Ten more initial networks, to see how often a reading lies above its null where there is nothing to find.
measure --program capri_milli_mixed $(printf "initial-%s\n" 5 6 7 8 9 10 11 12 13 14) > runs/initial.txt
for seed in 0 1; do
  measure --program capri_milli_v3 --seed $seed --log "$third/division-path/seed$seed.log" \
    $(files "$third/division-path/seed$seed" 10000 20000 25000 30000 60000 90000 96000 100000) \
    > runs/third-path-seed$seed.txt
done
