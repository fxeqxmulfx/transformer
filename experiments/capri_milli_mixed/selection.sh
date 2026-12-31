#!/usr/bin/env bash
# Read each intervention from frozen weights on the processor after training.
set -euo pipefail
trainer=${1:-target/release/capri-milli-mixed}
reader=${2:-../capri_milli_convergence/units_and_waves/target/release/units-and-waves}
output=${3:-runs/why/selection}
mkdir -p "$output"
exec 9>"$output/queue.lock"
flock --nonblock 9
for seed in {200..203}; do
    for treatment in squares mixed character permuted; do
        directory="$output/seed-$seed/$treatment"
        mkdir -p "$directory"
        if ! test -s "$directory/full-40000.tsv"; then
            "$trainer" why composition train "$directory" "$seed" "$treatment" 40000 >> "$directory/training.log"
        fi
        if ! test -s "$directory/selection.tsv"; then
            "$reader" selection 4 "$directory" > "$directory/reading.temporary"
            mv "$directory/reading.temporary" "$directory/selection.tsv"
        fi
        tail --lines=1 "$directory/selection.tsv"
    done
done
