#!/usr/bin/env bash
# Trains what the review asked for, the most telling first: queue-review.sh BINARY OUTDIR GPU_SLOT
set -euo pipefail
binary=$1 out=$2 slot=$3
plans=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
{ grep " 11\(09\|1[0-6]\) " "$plans/causes.plan"; } >"$out/review-1.plan"
{ grep "^sham-cut 100[1-6]" "$plans/shams.plan"; grep "^sham-chosen 102[1-4]" "$plans/shams.plan"; grep " 1101 .*read" "$plans/causes.plan"; } >"$out/review-2.plan"
{ grep "^\(flip\|sham-flip\) \(100[6-9]\|101[0-2]\) " "$plans/shams.plan"; } >"$out/review-3.plan"
grep -v "^#" "$plans/late.plan" >"$out/review-4.plan"
piece() {
    "$slot" bash -c "start=\$(date +%s); timeout 175 '$binary' planting 128 1 128 '$out/review-$1.csv' '$out/review-$1.plan' $2 $3 1 0.001:0.01:1e-8 --bound 6; echo review $1 exit \$? at \$(date +%T): \$((\$(date +%s) - start)) seconds"
}
for number in 1 2 3; do piece "$number" 300 0,100,300; done
piece 4 900 0,300,450,600,900
