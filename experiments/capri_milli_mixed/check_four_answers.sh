#!/usr/bin/env bash
# Check the predictions recorded in 4954b2c3f on one paired seed, without changing any training runs.
set -euo pipefail
seed=${1:?expected a seed number}
location=${2:-runs/why/composition}
trainer=${3:-target/release/capri-milli-mixed}
reader=${4:-../capri_milli_convergence/units_and_waves/target/release/units-and-waves}
[[ "$seed" =~ ^[0-9]+$ && -x "$trainer" && -x "$reader" && -d "$location/seed-$seed" ]] || exit 1
output="$location/transition/check-$seed"
mkdir -p "$output"

for size in 48 72; do
    directory="$location/seed-$seed/shuffle-$size"
    if [[ ${5:-} == --wait ]]; then
        until [[ -s "$directory/full-441047.tsv" ]]; do sleep 60; done
    fi
    test -s "$directory/full-441047.tsv"
    "$trainer" why composition trace "$directory" "$seed" "shuffle-$size" 80000 > "$output/trace-$size.temporary"
    mv "$output/trace-$size.temporary" "$output/trace-$size.tsv"
    "$reader" characters "$directory/weights-30000.f32" > "$output/characters-$size.tsv"
done

awk -F '\t' -v output="$output" -v source="$location/seed-$seed" '
function check_task(size,    path, rows, peak, step, previous, update, total, checks, addition) {
    path = output "/trace-" size ".tsv"
    while ((getline < path) > 0) {
        if ($4 != "ordinary") continue
        if (NF != 23 || $3 != 10000 * (1 + int(rows / 2)) || $5 != rows % 2) exit 1
        if (!$5) { previous = $13; total = $6 }
        else {
            if (total + $6 != 16384) exit 1
            if (!step || previous + $13 > peak) { peak = previous + $13; step = $3 }
        }
        rows++
    }
    close(path)
    if (rows != 16) exit 1
    path = output "/characters-" size ".tsv"
    if ((getline < path) != 1 || (getline < path) != 1 || NF != 6) exit 1
    leading[size] = $3
    multiplicity[size] = $5
    close(path)
    path = source "/shuffle-" size "/samples.tsv"
    if ((getline < path) != 1) exit 1
    while ((getline < path) > 0) {
        update = (update + 250 > 441047 ? 441047 : update + 250)
        if (NF != 19 || $1 != update || $6 != 16384 || $12 != 16384) exit 1
        if (update <= 80000 && 5 * $5 >= $6 && 10 * $5 < 3 * $6) checks++
        if (!addition && 10 * $11 >= 9 * $12) addition = update
    }
    close(path)
    if (update != 441047) exit 1
    maximum[size] = peak
    band[size] = checks + 0
    crossing[size] = addition ? addition : 441048
    print size, step, peak, leading[size], multiplicity[size], band[size], (addition ? addition : "censored")
}
BEGIN {
    OFS = "\t"
    print "shuffle", "peak_update", "four_leaders", "leading_character", "quotients_per_phase", "checks_in_band", "first_addition"
    check_task(48)
    check_task(72)
    print "peak_above_40_percent_at_48", (5 * maximum[48] > 2 * 16384 ? "pass" : "fail")
    print "peak_below_10_percent_at_72", (10 * maximum[72] < 16384 ? "pass" : "fail")
    print "four_quotients_per_phase_at_48", (multiplicity[48] == 4 ? "pass" : "fail")
    print "more_checks_in_band_at_48", (band[48] > band[72] ? "pass" : "fail")
    print "addition_later_at_48", (crossing[48] == 441048 && crossing[72] == 441048 ? "unresolved" : (crossing[48] > crossing[72] ? "pass" : "fail"))
}' > "$output/summary.temporary"
mv "$output/summary.temporary" "$output/summary.tsv"
cat "$output/summary.tsv"
