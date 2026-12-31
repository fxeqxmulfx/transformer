#!/usr/bin/env bash
# Replicate the late intervention on the reserved seed after the earlier prediction study has run.
set -euo pipefail
location=${1:-runs/why/composition}
output="$location/quartet-intervention"
program=${2:-"$output/intervene"}
[[ -x "$program" && -d "$location/seed-203" ]] || exit 1
[[ $# -le 3 && ( $# -lt 3 || $3 == --wait ) ]] || exit 1
for input in "$location/quartet-power/reserved-quartets.tsv" "$location/seed-203"/shuffle-{48,72}/weights-120000.f32; do
    if [[ ${3:-} == --wait ]]; then
        until [[ -s "$input" ]]; do sleep 60; done
    fi
    test -s "$input"
done
mkdir -p "$output"
for size in 48 72; do
    target="$output/reserved-$size"
    "$program" "$location/seed-203/shuffle-$size" 203 "shuffle-$size" 6 120000 > "$target.temporary"
    mv "$target.temporary" "$target.tsv"
done
awk -F '\t' '
    BEGIN {OFS="\t"; print "task","sample","correct_to_opposite","lost","largest_control","prediction"}
    FNR==1 {next}
    $1!=203 || $3!=120000 || NF!=17 || $7!=16384 {exit 1}
    $5=="odd" {
        key=$2 SUBSEP $4
        if ($6<0 || $6>3 || seen[key,$6]++) exit 1
        if (!$6) {opposite[key]=$13; lost[key]=$13+$14+$15}
        else if ($13>largest[key]) largest[key]=$13
    }
    END {
        split("shuffle-48 shuffle-72",tasks," ")
        split("ordinary division",samples," ")
        for (task=1; task<=2; task++) for (sample=1; sample<=2; sample++) {
            key=tasks[task] SUBSEP samples[sample]
            for (permutation=0; permutation<=3; permutation++) if (seen[key,permutation]!=1) exit 1
            if (task==1)
                result=(opposite[key]>=1000 && opposite[key]>largest[key] && 2*opposite[key]>lost[key] ? "pass" : "fail")
            else
                result=(!lost[key] ? "unresolved" : (2*opposite[key]<lost[key] ? "pass" : "fail"))
            print tasks[task], samples[sample], opposite[key], lost[key], largest[key]+0, result
        }
    }
' "$output/reserved-48.tsv" "$output/reserved-72.tsv" > "$output/reserved-summary.temporary"
mv "$output/reserved-summary.temporary" "$output/reserved-summary.tsv"
cat "$output/reserved-summary.tsv"
