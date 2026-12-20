#!/usr/bin/env bash
# Gathers the finished runs of a directory into one JSON for the Field Notes article.
#   ./collect.sh runs/cohort ../rotate90_analytic/blog/src/capri-milli-v3-runs.json
# For each LABEL.log with a test at its end: the shape, the seed, the updates at which the bound on the
# hops rose, the test and the stream's RMS, with the activation, the rate and the decay. For each
# model that has its options first, also what `trace` reads of LABEL.f32, at the passes of its test.
# Needs jq and build/capri_milli_v3.
set -euo pipefail
runs=$1 output=$2
here=$(cd "$(dirname "$0")" && pwd)
all=$(mktemp)
trap 'rm -f "$all"' EXIT
for log in "$runs"/*.log; do
  label=$(basename "$log" .log)
  [[ $(grep -c "right answers" "$log") -gt 0 ]] || { echo "$label has no test yet" >&2; continue; }
  layers=$(sed -nE '1s/^([0-9]+) blocks.*/\1/p' "$log")
  units=$(sed -nE '1s/.*feed-forward ([0-9]+):.*/\1/p' "$log")
  activation=$(sed -nE '1s/.* passes, ([a-z0-9-]+).*/\1/p' "$log")  # the first logs name none: SiLU
  activation=${activation:-silu}
  traces='{}'
  if grep -q 'options and last table first' "$log"; then
    for passes in $(sed -n '/^test/,$p' "$log" | sed -nE 's/^  passes +([0-9]+) .*/\1/p'); do
      reading=$("$here/build/capri_milli_v3" trace "${log%.log}.f32" --layers "$layers" --feed-forward "$units" --activation "$activation" --passes "$passes" |
        tail -n +3 | jq -Rsc 'def rows: split("\n") | map(select(length > 0) | [splits(" +") | select(length > 0) | tonumber] | .[1:]);
          capture("^(?<solved>[0-9. \n]+)\nattention[^\n]*\n(?<ahead>[0-9. \n]+)$") | map_values(rows)')
      traces=$(jq -c --arg passes "$passes" --argjson reading "$reading" '.[$passes] = $reading' <<<"$traces")
    done
  fi
  jq -Rsc --arg label "$label" --arg activation "$activation" --argjson traces "$traces" '
    def list: [splits(" +") | select(length > 0)];
    def after($name): ltrimstr(" " * 13 + $name) | list;
    split("\n") as $lines
    | ($lines[0] | capture("^(?<layers>[0-9]+) blocks, width (?<width>[0-9]+), (?<heads>[0-9]+) heads, feed-forward (?<feedForward>[0-9]+): (?<parameters>[0-9]+) parameters, trained at (?<least>[0-9]+) to (?<most>[0-9]+) passes") | map_values(tonumber)) as $shape
    | ($lines[1] | capture("(?<order>options and last table|first table) first, starts (?<starts>anywhere|at the first table); rate (?<rate>[0-9.e-]+), decay (?<decay>[0-9.e-]+), (?<updates>[0-9]+) updates, seed (?<seed>[0-9]+)")) as $run
    | ([$lines[] | startswith("test:")] | index(true)) as $test
    | $shape + {
        label: $label, seed: ($run.seed | tonumber), updates: ($run.updates | tonumber),
        activation: $activation, rate: ($run.rate | tonumber), decay: ($run.decay | tonumber),
        optionsFirst: ($run.order != "first table"), startsAnywhere: ($run.starts == "anywhere"),
        learned: [$lines[] | capture("^ *(?<update>[0-9]+)  (?<hops>[0-9]+) hops: ") | [(.hops | tonumber), (.update | tonumber)]],
        test: [$lines[$test + 1:] | map(select(length > 0)) | range(0; length; 5) as $at | .[$at:$at + 5]
          | (.[0] | capture("passes +(?<passes>[0-9]+)  loss (?<loss>[0-9.]+)") | map_values(tonumber)) + {
              right: (.[4] | after("right answers") | map(split("/")[0] | tonumber)),
              asked: (.[4] | after("right answers") | .[0] | split("/")[1] | tonumber),
              rms: (.[1] | after("rms, all tokens") | map(tonumber)),
              rmsAtTheAnswer: (.[2] | after("rms, at the answer") | map(tonumber)) }],
        traces: $traces
      }' "$log" >> "$all"
done
jq -sc '{runs: .}' "$all" > "$output"
