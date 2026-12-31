#!/usr/bin/env bash
# Run the preregistered cohort in series. Reuse only checkpoints made by this binary.
set -euo pipefail
program=${1:-target/release/capri-milli-mixed}
output=${2:-runs/why/composition}
mkdir -p "$output"
exec 9>"$output/queue.lock"
flock --nonblock 9
sha256sum "$program" | cut --delimiter=' ' --fields=1 > "$output/current.sha256"
if test -f "$output/program.sha256"; then
    cmp "$output/current.sha256" "$output/program.sha256"
else
    cp "$output/current.sha256" "$output/program.sha256"
fi

run_composition() {
    local seed=$1 task=$2 stop=$3 directory="$output/seed-$1/$2"
    mkdir -p "$directory"
    if test -s "$directory/full-$stop.tsv" || test -s "$directory/full-441047.tsv"; then
        return
    fi
    printf '%s %s %s\n' "$(date --iso-8601=seconds)" "$seed" "$task"
    "$program" why composition train "$directory" "$seed" "$task" "$stop" >> "$directory/training.log"
    tail --lines=1 "$directory/full-$stop.tsv"
}

# Compare all six tasks on the first seed before extending to the final endpoints.
for task in original shuffle-0 shuffle-24 shuffle-48 shuffle-72 shuffle-96; do
    run_composition 200 "$task" 40000
done

for seed in {200..231}; do
    run_composition "$seed" original 441047
    if ((seed <= 203)); then
        for size in 0 24 48 72 96; do
            run_composition "$seed" "shuffle-$size" 441047
        done
    fi
done
