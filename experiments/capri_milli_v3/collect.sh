#!/usr/bin/env bash
# Gathers finished runs into one JSON for the Field Notes article; README.md has the article's command.
#   ./collect.sh OUTPUT.json TRACED LOG...
# A log of N-Hop Lookup gives an entry of `runs`: the shape, the activation, the rate, the decay and the
# seed, the updates at which the bound on the hops rose, for every report the longest chain such that it
# and every shorter one is answered 90% of the time, by the passes 1, 2, 3, 5 and 10, the last report's
# training loss by the passes 1 to 5, the test and the stream's RMS. For a label that the pattern TRACED
# matches, also what `trace` reads of LABEL.f32 beside the log, at the passes of its test. A log of
# `divide` gives an entry of `divisions`: the reports' updates that first answer 4%, 50%, 90% and 99% of
# the held-out sample, and the share of the whole held-out half answered at the end.
# Needs jq and build/capri_milli_v3.
set -euo pipefail
output=$1 traced=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
all=$(mktemp)
trap 'rm -f "$all"' EXIT
for log in "$@"; do
  label=$(basename "$log" .log)
  if [[ $(head -n 1 "$log") == "(a / b + c) mod 97"* ]]; then
    grep -q '^whole halves' "$log" || { echo "$label is not finished" >&2; continue; }
    jq -Rsc --arg label "$label" '
      split("\n") as $lines
      | ($lines[0] | capture("feed-forward (?<feedForward>[0-9]+): (?<parameters>[0-9]+) parameters, 1 passes, (?<activation>[a-z0-9-]+)")) as $shape
      | ($lines[1] | capture("rate (?<rate>[0-9.e-]+), decay (?<decay>[0-9.e-]+), (?<updates>[0-9]+) updates, seed (?<seed>[0-9]+)") | map_values(tonumber)) as $run
      | [$lines[] | capture("^ *(?<update>[0-9]+)  train .*  held-out [0-9.]+ right (?<share>[0-9.]+)") | map_values(tonumber)] as $reports
      | ([$lines[] | capture("^(?<hide>[0-9]+) pairs .* hidden whole: (?<hiddenTriples>[0-9]+) triples") | map_values(tonumber)] | first) as $hiding
      | ($lines[] | select(startswith("whole halves")) | capture("seen [0-9.]+ right (?<seen>[0-9.]+)  held-out [0-9.]+ right (?<held>[0-9.]+)") | map_values(tonumber)) as $end
      | {division: ({label: $label, activation: $shape.activation, feedForward: ($shape.feedForward | tonumber), parameters: ($shape.parameters | tonumber)}
          + $run + $end + {first: [0.04, 0.5, 0.9, 0.99 | . as $share | [$reports[] | select(.share >= $share) | .update][0]]}
          + if $hiding then $hiding + {
              hidden: ($lines[] | capture("^hidden pairs, all [0-9]+ triples: [0-9.]+ right (?<share>[0-9.]+)").share | tonumber),
              path: [$lines[] | capture("^ *(?<update>[0-9]+)  train .*  held-out [0-9.]+ right (?<held>[0-9.]+)  hidden pairs [0-9.]+ right (?<hidden>[0-9.]+)")
                | [.update, .held, .hidden] | map(tonumber)]} else {} end)}' "$log" >> "$all"
    continue
  fi
  [[ $(grep -c "right answers" "$log") -gt 0 ]] || { echo "$label has no test yet" >&2; continue; }
  layers=$(sed -nE '1s/^([0-9]+) blocks.*/\1/p' "$log")
  units=$(sed -nE '1s/.*feed-forward ([0-9]+):.*/\1/p' "$log")
  activation=$(sed -nE '1s/.* passes, ([a-z0-9-]+).*/\1/p' "$log")  # the first logs name none: SiLU
  activation=${activation:-silu}
  traces='{}'
  # shellcheck disable=SC2053  # the pattern is meant as one
  if [[ $label == $traced ]]; then
    for passes in $(sed -n '/^test/,$p' "$log" | sed -nE 's/^  passes +([0-9]+) .*/\1/p'); do
      reading=$("$here/build/capri_milli_v3" trace "${log%.log}.f32" --layers "$layers" --feed-forward "$units" --activation "$activation" --passes "$passes" |
        tail -n +3 | jq -Rsc 'def rows: split("\n") | map(select(length > 0) | [splits(" +") | select(length > 0) | tonumber] | .[1:]);
          capture("^(?<solved>[0-9. \n]+)\nattention[^\n]*\n(?<ahead>[0-9. \n]+)$") | map_values(rows)')
      traces=$(jq -c --arg passes "$passes" --argjson reading "$reading" '.[$passes] = $reading' <<<"$traces")
    done
  fi
  # The first logs say neither the passes of training, always 1 to 5 then, nor the starts, always the first table.
  jq -Rsc --arg label "$label" --arg activation "$activation" --argjson traces "$traces" '
    def list: [splits(" +") | select(length > 0)];
    def after($name): ltrimstr(" " * 13 + $name) | list;
    split("\n") as $lines
    | ($lines[0] | capture("^(?<layers>[0-9]+) blocks, width (?<width>[0-9]+), (?<heads>[0-9]+) heads, feed-forward (?<feedForward>[0-9]+): (?<parameters>[0-9]+) parameters(, trained at (?<least>[0-9]+) to (?<most>[0-9]+)| at any number of) passes")
        | .least //= "1" | .most //= "5" | map_values(tonumber)) as $shape
    | ($lines[1] | capture("(?<order>options and last table|first table) first(, starts (?<starts>anywhere|at the first table))?; rate (?<rate>[0-9.e-]+), decay (?<decay>[0-9.e-]+), (?<updates>[0-9]+) updates, seed (?<seed>[0-9]+)")) as $run
    | ([$lines[] | startswith("test:")] | index(true)) as $test
    | {run: ($shape + {
        label: $label, seed: ($run.seed | tonumber), updates: ($run.updates | tonumber),
        activation: $activation, rate: ($run.rate | tonumber), decay: ($run.decay | tonumber),
        optionsFirst: ($run.order != "first table"), startsAnywhere: ($run.starts == "anywhere"),
        learned: [$lines[] | capture("^ *(?<update>[0-9]+)  (?<hops>[0-9]+) hops: ") | [(.hops | tonumber), (.update | tonumber)]],
        climb: (reduce $lines[0:$test][] as $line ({update: 0, reports: []};
          if ($line | test("^ *[0-9]+  train")) then .update = ($line | capture("^ *(?<update>[0-9]+)").update | tonumber) | .reports += [[.update]]
          elif ($line | test("^  passes")) then .reports[-1] += [[$line | split("by hops ")[1] | splits(" ") | tonumber] | (map(. < 0.9) | index(true)) // length]
          else . end) | .reports),
        trainLoss: [$lines[] | select(test("^ *[0-9]+  train")) | split("by passes ")[1] | split("  ")[0] | splits(" ") | tonumber][-5:],
        test: [$lines[$test + 1:] | map(select(length > 0)) | range(0; length; 5) as $at | .[$at:$at + 5]
          | (.[0] | capture("passes +(?<passes>[0-9]+)  loss (?<loss>[0-9.]+)") | map_values(tonumber)) + {
              right: (.[4] | after("right answers") | map(split("/")[0] | tonumber)),
              asked: (.[4] | after("right answers") | .[0] | split("/")[1] | tonumber),
              rms: (.[1] | after("rms, all tokens") | map(tonumber)),
              rmsAtTheAnswer: (.[2] | after("rms, at the answer") | map(tonumber)) }],
        traces: $traces })}' "$log" >> "$all"
done
jq -sc '{runs: map(.run // empty), divisions: map(.division // empty)}' "$all" > "$output"
