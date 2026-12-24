#!/usr/bin/env bash
# Measures recorded division runs of capri_milli_v3, whose folder of runs is the argument, into runs/. A run that kept a
# file every 1,000 updates is measured on every one of its last tenth and on a sample before it. 229 files, 6 to 9
# seconds each on 6 free threads.
set -euo pipefail
cd "$(dirname "$0")"
recorded=${1:-../capri_milli_v3/runs}
mkdir -p runs
measure() { nice -n 15 target/release/capri-milli-conditions "$@"; }
# files RUN UPDATE... : the weights that a run kept
files() { local run=$1; shift; printf "$recorded/$run-%s.f32\n" "$@"; }

for seed in 0 1; do
  measure --seed $seed --log "$recorded/division-path/seed$seed.log" $(files division-path/seed$seed \
    1000 5000 10000 {14..30..2}000 {35..90..5}000 {91..100}000) > runs/path-seed$seed.txt
  measure --seed $seed --hide-pairs 500 --log "$recorded/division-hidden/seed$seed.log" \
    $(files division-hidden/seed$seed 20000 50000 {90..100}000) > runs/hidden-seed$seed.txt
done
# The file without a number has the weights after the last update, 441,047.
measure --seed 0 --hide-pairs 500 --log "$recorded/division-hidden-long/seed0.log" $(files division-hidden-long/seed0 \
  1000 {5..395..5}000 {396..441}000) "$recorded/division-hidden-long/seed0.f32" > runs/hidden-long-seed0.txt
for run in bounded-silu-rate0.003-seed0 bounded-silu-seed{0,1,2}; do
  measure --seed "${run: -1}" --log "$recorded/cohort/division/$run.log" "$recorded/cohort/division/$run.f32"
done > runs/last.txt
# SiLU is bounded-silu with a constant that no value reaches.
for run in silu-rate0.003-seed0 silu-seed{0,1,2}; do
  measure --seed "${run: -1}" --bound 1e6 --log "$recorded/cohort/division/$run.log" \
    "$recorded/cohort/division/$run.f32"
done >> runs/last.txt
# How much the loss changes when the last band of LeRoPE turns less, in FP64.
cargo run --quiet --release --features double --target-dir target/double -- --lower-offset 15 \
  "$recorded/division-hidden-long/seed0.f32" $(files division-path/seed0 100000) \
  $(files division-path/seed1 100000) > runs/offset.txt
