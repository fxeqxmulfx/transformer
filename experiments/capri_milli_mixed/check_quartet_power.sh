#!/usr/bin/env bash
# Score the reserved seed after its five checkpoints and ordinary replay become available.
set -euo pipefail
location=${1:-runs/why/composition}
output="$location/quartet-power"
reader=${2:-../capri_milli_convergence/units_and_waves/target/release/units-and-waves}
predictor=${3:-"$output/predict"}
[[ -x "$reader" && -x "$predictor" && -d "$location/seed-203" ]] || exit 1
[[ $# -le 4 && ( $# -lt 4 || $4 == --wait ) ]] || exit 1
for seed in 200 201 202; do
    test -s "$output/seed-$seed.tsv"
done
for input in "$location/seed-203"/shuffle-{0,24,48,72,96}/weights-120000.f32 \
        "$location/transition/check-203/trace-48.tsv"; do
    if [[ ${4:-} == --wait ]]; then
        until [[ -s "$input" ]]; do sleep 60; done
    fi
    test -s "$input"
done

"$reader" ambiguity "$location/seed-203"/shuffle-{0,24,48,72,96}/weights-{10000,30000}.f32 \
    "$location/seed-203/shuffle-48"/weights-{20000,40000,50000,60000,70000,80000}.f32 \
    > "$output/seed-203.temporary"
mv "$output/seed-203.temporary" "$output/seed-203.tsv"
for report in quartets snapshots plateau; do
    "$predictor" "$location" "--$report" --reserved > "$output/reserved-$report.temporary"
    mv "$output/reserved-$report.temporary" "$output/reserved-$report.tsv"
    cat "$output/reserved-$report.tsv"
done
