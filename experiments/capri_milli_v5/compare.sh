#!/usr/bin/env bash
# For each seed given, a row of v2 and a row of v5: the updates at which the samples of 16,384 triples that a report
# scores first pass each share, and the shares of the whole sets at the last update.
set -euo pipefail
cd "$(dirname "$0")"
echo "| Seed | Model | Held-out 50% | Held-out 99% | Hidden pairs 10% | Hidden pairs 90% | Held-out at the end | Hidden pairs at the end |"
echo "|---|---|---|---|---|---|---|---|"
for seed in "$@"; do
    for model in v2 v5; do
        if [ "$model" = v2 ]; then log="../capri_milli_mixed/runs/why/cohort/s$seed/train.log"; else log="runs/cohort/s$seed/train.log"; fi
        awk -v seed="$seed" -v model="$model" '
            function first(name, share) { return (name, share) in passed ? passed[name, share] : "never" }
            {
                for (field = 1; field < NF; field++)
                    if ($field == "held-out" || $field == "pairs") value[$field] = $(field + 3)
            }
            $2 == "train" {
                for (name in value)
                    for (percent = 10; percent <= 99; percent += (percent == 90 ? 9 : 40))
                        if (value[name] * 100 >= percent && !((name, percent) in passed)) passed[name, percent] = $1
            }
            $1 == "final" { ended = 1 }
            END {
                if (!ended) { print "seed " seed " of " model " has not ended" > "/dev/stderr"; exit 1 }
                printf "| %s | %s | %s | %s | %s | %s | %.2f%% | %.2f%% |\n", seed, model, first("held-out", 50), first("held-out", 99),
                    first("pairs", 10), first("pairs", 90), 100 * value["held-out"], 100 * value["pairs"]
            }' "$log"
    done
done
