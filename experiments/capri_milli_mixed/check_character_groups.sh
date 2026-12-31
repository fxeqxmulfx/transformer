#!/usr/bin/env bash
# Run the held-out comparison in tracks/character-groups.md once all five tasks reach the horizon.
set -euo pipefail
location=${1:-runs/why/composition}
output="$location/character-groups"
reader=${2:-../capri_milli_convergence/units_and_waves/target/release/units-and-waves}
predictor=${3:-"$output/predict"}
[[ -x "$reader" && -x "$predictor" && -d "$location/seed-203" ]] || exit 1
[[ $# -le 4 && ( $# -lt 4 || $4 == --wait ) ]] || exit 1
for seed in 200 201 202; do
    test -s "$output/seed-$seed.tsv"
done
for size in 0 24 48 72 96; do
    checkpoint="$location/seed-203/shuffle-$size/weights-120000.f32"
    if [[ ${4:-} == --wait ]]; then
        until [[ -s "$checkpoint" ]]; do sleep 60; done
    fi
    test -s "$checkpoint"
done

"$reader" ambiguity "$location/seed-203"/shuffle-{0,24,48,72,96}/weights-{10000,30000}.f32 \
    > "$output/seed-203.temporary"
mv "$output/seed-203.temporary" "$output/seed-203.tsv"
"$predictor" "$location" --reserved > "$output/reserved.temporary"
mv "$output/reserved.temporary" "$output/reserved.tsv"
cat "$output/reserved.tsv"
